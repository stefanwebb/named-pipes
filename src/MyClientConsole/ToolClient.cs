// © 2025–2026, Stefan Webb. Some Rights Reserved.
// Licensed under CC BY-SA 4.0
//
// C# client for the Named Pipe Tools protocol.
// Mirrors the Python ToolClient in src/named_pipes/tools/client.py.
// See named-pipe-tools.md for the full specification.

using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

class EventReceivedEventArgs(string @event, JsonObject data) : EventArgs
{
    public string Event { get; } = @event;
    public JsonObject Data { get; } = data;
}

class HandlerFailedEventArgs(string @event, Exception exception) : EventArgs
{
    public string Event { get; } = @event;
    public Exception Exception { get; } = exception;
}

/// <summary>Thrown when the server's pipe does not exist: the server is not running.</summary>
class ServerNotFoundException(string pipePath)
    : IOException($"server pipe '{pipePath}' not found. Is the server running?")
{
    public string PipePath { get; } = pipePath;
}

/// <summary>
/// C# client for the Named Pipe Tools protocol.
///
/// Connects to a ToolServer at {dir}/tool-{name} and receives events on a
/// per-process downstream pipe at {dir}/tool-{name}-{pid}, where {dir} is
/// /tmp unless the NAMED_PIPES_DIR environment variable is set.
///
/// Typical usage:
///   using var client = new ToolClient("demo");
///   client.On("pong", _ => Console.WriteLine("pong"));
///   client.StartListening();
///   client.Subscribe();
///   client.SendCommand("ping");
///   client.Unsubscribe();
///
/// A line that is not a JSON object is skipped, and a handler that throws is
/// reported through HandlerFailed: neither ends the listener.
/// </summary>
class ToolClient : IDisposable
{
    [DllImport("libc", SetLastError = true)]
    private static extern int mkfifo(string pathname, uint mode);

    [DllImport("libc", SetLastError = true)]
    private static extern int unlink(string pathname);

    // rw------- : a pipe carries prompts and transcripts, and /tmp is shared.
    private const uint FifoMode = 0x180;

    private readonly string _downstreamPath;
    private readonly int _pid;

    private readonly StreamWriter _writer;
    private readonly StreamReader _reader;
    private readonly Lock _writeLock = new();

    private Thread? _listenerThread;
    private readonly ManualResetEventSlim _subscribedEvent = new(false);
    private readonly ManualResetEventSlim _done = new(false);
    private volatile bool _stopping;
    private bool _disposed;

    private readonly ConcurrentDictionary<string, Action<JsonObject>> _handlers = new();

    /// <summary>Fired for every event received from the server (except "subscribed").</summary>
    public event EventHandler<EventReceivedEventArgs>? EventReceived;

    /// <summary>Fired when a handler throws. The listener carries on.</summary>
    public event EventHandler<HandlerFailedEventArgs>? HandlerFailed;

    /// <summary>Directory that holds the pipes: NAMED_PIPES_DIR, or /tmp.</summary>
    public static string PipeDirectory
    {
        get
        {
            var dir = Environment.GetEnvironmentVariable("NAMED_PIPES_DIR");
            return string.IsNullOrEmpty(dir) ? "/tmp" : dir;
        }
    }

    /// <summary>The pipe a server named <paramref name="name"/> listens on.</summary>
    public static string PipePath(string name) => Path.Combine(PipeDirectory, $"tool-{name}");

    /// <exception cref="ServerNotFoundException">No server pipe exists.</exception>
    public ToolClient(string name)
    {
        var pipeName = PipePath(name);
        _pid = Environment.ProcessId;
        _downstreamPath = $"{pipeName}-{_pid}";

        if (!File.Exists(pipeName))
            throw new ServerNotFoundException(pipeName);

        // Create the per-client downstream FIFO for server → client messages.
        unlink(_downstreamPath); // remove stale pipe if present
        if (mkfifo(_downstreamPath, FifoMode) != 0)
            throw new IOException($"mkfifo failed for {_downstreamPath}");

        try
        {
            // Open downstream FIFO O_RDWR (FileAccess.ReadWrite) so the open does
            // not block waiting for a writer — the server opens its write end later
            // when it processes our subscribe command.
            _reader = new StreamReader(
                new FileStream(
                    _downstreamPath,
                    FileMode.Open,
                    FileAccess.ReadWrite,
                    FileShare.ReadWrite
                )
            );

            // Open upstream FIFO O_RDWR — the server already has it open O_RDWR,
            // so this does not block either.
            _writer = new StreamWriter(
                new FileStream(pipeName, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite)
            )
            {
                AutoFlush = true,
            };
        }
        catch
        {
            // Leave nothing behind for a server that is not there.
            _reader?.Dispose();
            unlink(_downstreamPath);
            throw;
        }
    }

    // --- event handler registration ---

    /// <summary>Register a handler called whenever the server sends the named event.</summary>
    public void On(string eventName, Action<JsonObject> handler) => _handlers[eventName] = handler;

    // --- sending ---

    /// <summary>Send {"pid": ..., "cmd": cmd, ...extra} to the server.</summary>
    public void SendCommand(string cmd, JsonObject? extra = null)
    {
        var payload = new JsonObject { ["pid"] = _pid, ["cmd"] = cmd };
        if (extra is not null)
            foreach (var prop in extra)
                payload[prop.Key] = prop.Value?.DeepClone();
        lock (_writeLock)
            _writer.WriteLine(payload.ToJsonString());
    }

    /// <summary>
    /// Send subscribe and block until the server confirms.
    /// With a timeout, give up after that long and return false: a pipe left
    /// behind by a crashed server exists but never answers.
    /// </summary>
    public bool Subscribe(TimeSpan? timeout = null)
    {
        SendCommand("subscribe");
        if (timeout is null)
        {
            _subscribedEvent.Wait();
            return true;
        }
        return _subscribedEvent.Wait(timeout.Value);
    }

    /// <summary>Send unsubscribe (no response expected).</summary>
    public void Unsubscribe() => SendCommand("unsubscribe");

    // --- background listener ---

    /// <summary>
    /// Start the background listener thread.
    /// Returns a ManualResetEventSlim that is set when the listener exits.
    /// </summary>
    public ManualResetEventSlim StartListening()
    {
        _done.Reset();
        _listenerThread = new Thread(ListenerLoop)
        {
            IsBackground = true,
            Name = "ToolClientListener",
        };
        _listenerThread.Start();
        return _done;
    }

    private void ListenerLoop()
    {
        try
        {
            while (true)
            {
                var line = _reader.ReadLine();
                if (line is null || _stopping)
                    break;
                if (string.IsNullOrWhiteSpace(line))
                    continue;

                var obj = ParseEvent(line);
                if (obj is null)
                    continue;
                var eventName = EventName(obj);

                if (eventName == "subscribed")
                {
                    _subscribedEvent.Set();
                    continue;
                }

                Dispatch(eventName, obj);
            }
        }
        catch (ObjectDisposedException) { }
        catch (IOException) { }
        finally
        {
            _done.Set();
        }
    }

    /// <summary>The JSON object on a line, or null if the line is anything else.</summary>
    private static JsonObject? ParseEvent(string line)
    {
        try
        {
            return JsonNode.Parse(line) as JsonObject;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static string EventName(JsonObject obj)
    {
        if (obj["event"] is JsonValue value && value.TryGetValue<string>(out var name))
            return name ?? "";
        return "";
    }

    private void Dispatch(string eventName, JsonObject obj)
    {
        try
        {
            if (_handlers.TryGetValue(eventName, out var handler))
                handler(obj);

            EventReceived?.Invoke(this, new EventReceivedEventArgs(eventName, obj));
        }
        catch (Exception ex)
        {
            // An unhandled exception on this thread would end the process.
            try
            {
                HandlerFailed?.Invoke(this, new HandlerFailedEventArgs(eventName, ex));
            }
            catch { }
        }
    }

    // --- cleanup ---

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _stopping = true;
        WakeListener();
        _listenerThread?.Join(TimeSpan.FromSeconds(2));
        try
        {
            _writer.Dispose();
        }
        catch { }
        try
        {
            _reader.Dispose();
        }
        catch { }
        unlink(_downstreamPath); // delete the downstream FIFO we created
    }

    /// <summary>
    /// End the listener's blocking ReadLine. The FIFO is open O_RDWR, so it
    /// never reaches end-of-file; a blank line written to our own pipe is
    /// what returns the read.
    /// </summary>
    private void WakeListener()
    {
        if (_listenerThread is null)
            return;
        try
        {
            using var wake = new FileStream(
                _downstreamPath,
                FileMode.Open,
                FileAccess.Write,
                FileShare.ReadWrite
            );
            wake.WriteByte((byte)'\n');
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }
}
