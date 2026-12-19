// Author: Sandeep Belgavi
package dev.belgavi.llm.l04;

import com.fasterxml.jackson.databind.JsonNode;
import dev.belgavi.llm.l03.DatasetBuilder;
import dev.belgavi.llm.l03.Jsonl;
import dev.belgavi.llm.l03.Row;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

/**
 * Builds the fine-tuning files with lesson 3's pipeline (clean, dedup, split by customer) and
 * shows what the trainer will actually see. Python trains on {@code train.jsonl} and
 * {@code validation.jsonl}; {@link Compare} grades on {@code test.jsonl}.
 *
 * <pre>TrainingExport raw.jsonl out-dir</pre>
 */
public final class TrainingExport {
    private TrainingExport() {}

    /** The same ChatML text Python's {@code data.render_prompt} produces for the open assistant turn. */
    public static String chatMlPrompt(List<Row.Message> context) {
        StringBuilder sb = new StringBuilder();
        for (Row.Message m : context) {
            sb.append("<|im_start|>").append(m.role()).append('\n').append(m.content()).append("<|im_end|>\n");
        }
        return sb.append("<|im_start|>assistant\n").toString();
    }

    public static DatasetBuilder.Result export(Path raw, Path outDir) throws IOException {
        List<JsonNode> rows = Jsonl.readTree(raw);
        DatasetBuilder.Result r = DatasetBuilder.build(rows, 1);
        Jsonl.write(outDir.resolve("train.jsonl"), r.splits().train());
        Jsonl.write(outDir.resolve("validation.jsonl"), r.splits().validation());
        Jsonl.write(outDir.resolve("test.jsonl"), r.splits().test());
        return r;
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 2) {
            System.err.println("usage: TrainingExport <raw.jsonl> <out-dir>");
            System.exit(2);
        }
        DatasetBuilder.Result r = export(Path.of(args[0]), Path.of(args[1]));
        System.out.printf("clean=%d train=%d validation=%d test=%d%n", r.cleanRows(),
                r.splits().train().size(), r.splits().validation().size(), r.splits().test().size());
        Row first = r.splits().train().get(0);
        List<Row.Message> ctx = first.messages().subList(0, first.messages().size() - 1);
        System.out.println("--- what the model is shown (loss is computed only on the reply) ---");
        System.out.print(chatMlPrompt(ctx));
        System.out.println("[reply] " + first.messages().get(first.messages().size() - 1).content());
    }
}
