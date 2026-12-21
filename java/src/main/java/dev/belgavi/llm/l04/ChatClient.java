// Author: Sandeep Belgavi
package dev.belgavi.llm.l04;

import dev.belgavi.llm.l03.Row;
import java.io.IOException;
import java.util.List;

/** One chat call. The model name picks base or tuned on the server. */
public interface ChatClient {
    String complete(String model, List<Row.Message> messages) throws IOException, InterruptedException;
}
