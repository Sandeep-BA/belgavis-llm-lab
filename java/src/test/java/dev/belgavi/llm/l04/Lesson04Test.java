// Author: Sandeep Belgavi
package dev.belgavi.llm.l04;

import static org.junit.jupiter.api.Assertions.*;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;
import dev.belgavi.llm.l03.Jsonl;
import dev.belgavi.llm.l03.Row;
import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class Lesson04Test {
    private static final ObjectMapper M = new ObjectMapper();
    private static final String SYS = "You are the help-desk assistant for Belgavi's Book Store.";

    private static Row row(String id, String src, String label, String user, String reply) {
        return new Row(id, src, label, List.of(new Row.Message("system", SYS), new Row.Message("user", user),
                new Row.Message("assistant", reply)));
    }

    private static List<Row> rows(int n) {
        List<Row> out = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            boolean login = i % 2 == 0;
            out.add(row(String.format("CASE-%04d", i), "cust-" + i, login ? "login" : "billing",
                    (login ? "password locked " : "receipt charged ") + i, login ? "Reset it." : "Check receipt."));
        }
        return out;
    }

    /** A fake model server: "tuned" answers correctly, "base" always says the same wrong thing. */
    private static HttpServer server() throws IOException {
        HttpServer s = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        s.createContext("/v1/chat/completions", ex -> {
            JsonNode req = M.readTree(ex.getRequestBody());
            String model = req.get("model").asText();
            String user = req.get("messages").get(1).get("content").asText();
            String text = "tuned".equals(model) ? (user.startsWith("password") ? "Reset it." : "Check receipt.") : "Reset it.";
            byte[] body = M.writeValueAsBytes(M.createObjectNode().set("choices", M.createArrayNode()
                    .add(M.createObjectNode().set("message", M.createObjectNode().put("role", "assistant").put("content", text)))));
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, body.length);
            ex.getResponseBody().write(body);
            ex.close();
        });
        s.start();
        return s;
    }

    @Test
    void chatMlPromptMatchesPythonRenderer() {
        List<Row.Message> ctx = List.of(new Row.Message("system", "S"), new Row.Message("user", "U"));
        assertEquals("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n",
                TrainingExport.chatMlPrompt(ctx));
    }

    @Test
    void evalPromptsAreFixedAndSpreadWhateverTheInputOrder() {
        List<Row> all = rows(100);
        List<Row> shuffled = new ArrayList<>(all);
        java.util.Collections.reverse(shuffled);
        List<Row> a = EvalPrompts.select(all, 20);
        assertEquals(20, a.size());
        assertEquals(a, EvalPrompts.select(shuffled, 20));
        assertEquals(20, a.stream().map(Row::id).distinct().count());
        assertEquals("CASE-0000", a.get(0).id());
        assertEquals("CASE-0095", a.get(19).id());
        assertEquals(5, EvalPrompts.select(rows(5), 20).size());
    }

    @Test
    void compareScoresBaseAndTunedOverHttp() throws Exception {
        HttpServer s = server();
        try {
            String url = "http://127.0.0.1:" + s.getAddress().getPort();
            List<Row> prompts = rows(20);
            Compare.Report rep = Compare.run(new HttpChatClient(url), "base", "tuned", prompts,
                    Compare.replyToLabel(rows(10)));
            assertEquals(20, rep.n());
            assertEquals(20, rep.tunedExact());
            assertEquals(10, rep.baseExact());
            assertEquals(20, rep.tunedLabel());
            assertEquals(10, rep.baseLabel());
            assertTrue(Compare.format(rep).contains("tuned 20/20"));
        } finally {
            s.stop(0);
        }
    }

    @Test
    void clientRejectsOtherSchemesAndHttpErrors() throws Exception {
        assertThrows(IllegalArgumentException.class, () -> new HttpChatClient("file:///etc/passwd"));
        HttpServer s = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        s.createContext("/", ex -> {
            ex.sendResponseHeaders(400, -1);
            ex.close();
        });
        s.start();
        try {
            HttpChatClient c = new HttpChatClient("http://127.0.0.1:" + s.getAddress().getPort());
            assertThrows(IOException.class, () -> c.complete("tuned", List.of(new Row.Message("user", "hi"))));
        } finally {
            s.stop(0);
        }
    }

    @Test
    void exportWritesLeakFreeSplitsFromRawJsonl(@TempDir Path dir) throws Exception {
        List<String> lines = new ArrayList<>();
        for (Row r : rows(60)) {
            // ten customers, so there are groups to split
            lines.add(M.writeValueAsString(Jsonl.toTree(row(r.id(), "cust-" + (Integer.parseInt(r.id().substring(5)) % 10),
                    r.label(), "case words unique" + r.id().substring(5) + " alpha beta gamma delta" + r.id().substring(5),
                    r.messages().get(2).content()))));
        }
        Path raw = dir.resolve("raw.jsonl");
        Files.write(raw, lines, StandardCharsets.UTF_8);
        var res = TrainingExport.export(raw, dir.resolve("out"));
        assertEquals(60, res.rawRows());
        List<Row> tr = Compare.readRows(dir.resolve("out/train.jsonl"));
        List<Row> te = Compare.readRows(dir.resolve("out/test.jsonl"));
        assertFalse(tr.isEmpty());
        assertFalse(te.isEmpty());
        assertTrue(tr.stream().map(Row::source).noneMatch(src -> te.stream().anyMatch(t -> t.source().equals(src))));
    }
}
