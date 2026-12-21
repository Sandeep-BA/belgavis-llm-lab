// Author: Sandeep Belgavi
package dev.belgavi.llm.l04;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import dev.belgavi.llm.l03.Row;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.List;

/**
 * Client for any OpenAI-compatible {@code /v1/chat/completions} endpoint: llama.cpp's
 * {@code llama-server}, Ollama, vLLM, or this lesson's CPU server ({@code l04_lora.serve}).
 */
public final class HttpChatClient implements ChatClient {
    private static final ObjectMapper M = new ObjectMapper();
    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
    private final URI uri;

    /** {@code baseUrl} such as {@code http://127.0.0.1:8000}; only http/https is accepted. */
    public HttpChatClient(String baseUrl) {
        URI u = URI.create(baseUrl.replaceAll("/+$", "") + "/v1/chat/completions");
        if (!"http".equals(u.getScheme()) && !"https".equals(u.getScheme())) {
            throw new IllegalArgumentException("endpoint must be http or https: " + baseUrl);
        }
        this.uri = u;
    }

    @Override
    public String complete(String model, List<Row.Message> messages) throws IOException, InterruptedException {
        ObjectNode body = M.createObjectNode().put("model", model).put("max_tokens", 60).put("temperature", 0);
        ArrayNode arr = body.putArray("messages");
        for (Row.Message m : messages) arr.addObject().put("role", m.role()).put("content", m.content());
        HttpRequest req = HttpRequest.newBuilder(uri).timeout(Duration.ofSeconds(120))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(M.writeValueAsString(body))).build();
        HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() != 200) {
            throw new IOException("HTTP " + resp.statusCode() + " from " + uri + ": " + resp.body());
        }
        JsonNode text = M.readTree(resp.body()).path("choices").path(0).path("message").path("content");
        if (!text.isTextual()) throw new IOException("no choices[0].message.content in the response");
        return text.asText().strip();
    }
}
