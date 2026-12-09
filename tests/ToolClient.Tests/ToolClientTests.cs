// © 2025–2026, Stefan Webb. Some Rights Reserved.
// Licensed under CC BY-SA 4.0
//
// Tests for the C# ToolClient against a real Python ToolServer
// (tests/tool_stub_server.py). The Python package must be importable by
// `python3`: run `pip install -e .` in the repository first.

using System.Diagnostics;
using System.Text.Json.Nodes;
using Xunit;

public class ToolClientTests : IDisposable
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(5);

    private readonly string _name;
    private readonly Process _server;

    public ToolClientTests()
    {
        _name = NewName();
        _server = StartServer(_name);
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private static string NewName() => $"cs{Guid.NewGuid():N}";

    private static Process StartServer(string name, string flags = "")
    {
        // Output is …/tests/ToolClient.Tests/bin/Debug/net10.0/ — 5 levels up.
        var repoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "../../../../.."));
        var script = Path.Combine(repoRoot, "tests", "tool_stub_server.py");

        var psi = new ProcessStartInfo
        {
            FileName = "python3",
            Arguments = $"{script} {name} {flags}",
            WorkingDirectory = repoRoot,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            UseShellExecute = false,
        };
        var proc = Process.Start(psi)!;

        // Wait until the server signals it is ready.
        while (true)
        {
            var line = proc.StandardOutput.ReadLine();
            if (line is null)
                throw new InvalidOperationException("Server exited before becoming ready.");
            if (line.Contains("ready"))
                break;
        }
        return proc;
    }

    private static void StopServer(Process server)
    {
        try
        {
            server.StandardInput.Close(); // the stub stops when its stdin closes
            if (!server.WaitForExit(5000))
                server.Kill();
        }
        catch
        { /* already exited */
        }
        server.Dispose();
    }

    private ToolClient Connect()
    {
        var client = new ToolClient(_name);
        client.StartListening();
        Assert.True(client.Subscribe(Timeout), "the server did not confirm the subscription");
        return client;
    }

    /// <summary>Send a command and return the first event with the given name.</summary>
    private static JsonObject Ask(
        ToolClient client,
        string cmd,
        string replyEvent,
        JsonObject? extra = null
    )
    {
        JsonObject? reply = null;
        using var received = new ManualResetEventSlim(false);
        client.On(replyEvent, msg =>
        {
            reply = msg;
            received.Set();
        });
        client.SendCommand(cmd, extra);
        Assert.True(received.Wait(Timeout), $"no '{replyEvent}' in answer to '{cmd}'");
        return reply!;
    }

    // -----------------------------------------------------------------------
    // Tests
    // -----------------------------------------------------------------------

    [Fact]
    public void Ping_ReturnsPong()
    {
        using var client = Connect();
        var reply = Ask(client, "ping", "pong");
        Assert.Equal("pong", reply["event"]!.GetValue<string>());
    }

    [Fact]
    public void Command_WithFields_IsAnswered()
    {
        using var client = Connect();
        var reply = Ask(client, "greet", "greeting", new JsonObject { ["name"] = "Ada" });
        Assert.Equal("Hello, Ada!", reply["message"]!.GetValue<string>());
    }

    [Fact]
    public void EventReceived_FiresForEveryEvent()
    {
        using var client = Connect();
        // EventReceived fires after the event's own handler, so wait for it
        // here and not for the handler.
        using var seen = new ManualResetEventSlim(false);
        client.EventReceived += (_, e) =>
        {
            if (e.Event == "pong")
                seen.Set();
        };
        client.SendCommand("ping");
        Assert.True(seen.Wait(Timeout), "EventReceived did not fire for 'pong'");
    }

    [Fact]
    public void HandlerThatThrows_IsReported_AndTheListenerCarriesOn()
    {
        using var client = Connect();
        HandlerFailedEventArgs? failure = null;
        using var failed = new ManualResetEventSlim(false);
        client.HandlerFailed += (_, e) =>
        {
            failure = e;
            failed.Set();
        };
        client.On("pong", _ => throw new InvalidOperationException("handler bug"));

        client.SendCommand("ping");
        Assert.True(failed.Wait(Timeout), "the failure was not reported");
        Assert.Equal("pong", failure!.Event);
        Assert.Equal("handler bug", failure.Exception.Message);

        var reply = Ask(client, "greet", "greeting");
        Assert.Equal("Hello, World!", reply["message"]!.GetValue<string>());
    }

    [Fact]
    public void LinesThatAreNotJsonObjects_AreSkipped()
    {
        using var client = Connect();
        Ask(client, "garbage", "garbage_sent");
        Ask(client, "ping", "pong");
    }

    [Fact]
    public void MissingServer_Throws_AndLeavesNoPipeBehind()
    {
        var name = NewName();
        var error = Assert.Throws<ServerNotFoundException>(() => new ToolClient(name));
        Assert.Equal(ToolClient.PipePath(name), error.PipePath);
        Assert.False(File.Exists($"{ToolClient.PipePath(name)}-{Environment.ProcessId}"));
    }

    [Fact]
    public void Subscribe_TimesOut_WhenTheServerNeverAnswers()
    {
        var name = NewName();
        var deaf = StartServer(name, "--deaf");
        try
        {
            using var client = new ToolClient(name);
            client.StartListening();
            Assert.False(client.Subscribe(TimeSpan.FromMilliseconds(300)));
        }
        finally
        {
            StopServer(deaf);
        }
    }

    [Fact]
    public void Dispose_ReturnsPromptly_AndRemovesThePipe()
    {
        var client = Connect();
        var path = $"{ToolClient.PipePath(_name)}-{Environment.ProcessId}";
        Assert.True(File.Exists(path));

        var watch = Stopwatch.StartNew();
        client.Unsubscribe();
        client.Dispose();
        watch.Stop();

        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(1.5), $"Dispose took {watch.Elapsed}");
        Assert.False(File.Exists(path));
        client.Dispose(); // again: nothing to do
    }

    // -----------------------------------------------------------------------
    // Cleanup
    // -----------------------------------------------------------------------

    public void Dispose()
    {
        StopServer(_server);
    }
}
