// Author: Sandeep Belgavi
package dev.belgavi.llm.l04;

import dev.belgavi.llm.l03.Jsonl;
import dev.belgavi.llm.l03.Row;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Asks a base model and its fine-tuned version the same fixed prompts and grades both against the
 * reference reply. The replies in this synthetic data are templated (one per case category), so
 * "exact" is the answer equals the reference and "label" is the answer is the reply of the right
 * category. This is a smoke comparison, not an evaluation: lesson 5 does that properly.
 *
 * <pre>Compare http://127.0.0.1:8000 base tuned test.jsonl train.jsonl [n]</pre>
 */
public final class Compare {

    public record Item(String id, String label, String reference, String baseAnswer, String tunedAnswer) {}

    public record Report(List<Item> items, int baseExact, int tunedExact, int baseLabel, int tunedLabel) {
        public int n() {
            return items.size();
        }
    }

    private Compare() {}

    /** reply text to category, learned from the training rows (one reply per category). */
    public static Map<String, String> replyToLabel(List<Row> train) {
        Map<String, String> m = new HashMap<>();
        for (Row r : train) m.put(last(r), r.label());
        return m;
    }

    private static String last(Row r) {
        return r.messages().get(r.messages().size() - 1).content().strip();
    }

    public static Report run(ChatClient client, String baseModel, String tunedModel, List<Row> prompts,
                             Map<String, String> replyToLabel) throws IOException, InterruptedException {
        List<Item> items = new ArrayList<>();
        int bx = 0, tx = 0, bl = 0, tl = 0;
        for (Row r : prompts) {
            List<Row.Message> ctx = r.messages().subList(0, r.messages().size() - 1);
            String ref = last(r);
            String b = client.complete(baseModel, ctx), t = client.complete(tunedModel, ctx);
            bx += b.equals(ref) ? 1 : 0;
            tx += t.equals(ref) ? 1 : 0;
            bl += r.label().equals(replyToLabel.get(b)) ? 1 : 0;
            tl += r.label().equals(replyToLabel.get(t)) ? 1 : 0;
            items.add(new Item(r.id(), r.label(), ref, b, t));
        }
        return new Report(items, bx, tx, bl, tl);
    }

    public static String format(Report rep) {
        StringBuilder sb = new StringBuilder();
        for (Item i : rep.items()) {
            sb.append(String.format("%-9s %-9s base: %-40s tuned: %s%n", i.id(), i.label(), clip(i.baseAnswer()),
                    clip(i.tunedAnswer())));
        }
        sb.append(String.format("exact match   base %2d/%d   tuned %2d/%d%n", rep.baseExact(), rep.n(), rep.tunedExact(), rep.n()));
        sb.append(String.format("right category base %2d/%d   tuned %2d/%d%n", rep.baseLabel(), rep.n(), rep.tunedLabel(), rep.n()));
        return sb.toString();
    }

    private static String clip(String s) {
        String one = s.replace('\n', ' ');
        return one.length() <= 40 ? one : one.substring(0, 37) + "...";
    }

    static List<Row> readRows(Path p) throws IOException {
        return Jsonl.readTree(p).stream().map(Jsonl::toRow).toList();
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 5) {
            System.err.println("usage: Compare <base-url> <base-model> <tuned-model> <test.jsonl> <train.jsonl> [n]");
            System.exit(2);
        }
        int n = args.length > 5 ? Integer.parseInt(args[5]) : 20;
        List<Row> test = readRows(Path.of(args[3]));
        List<Row> train = readRows(Path.of(args[4]));
        Report rep = run(new HttpChatClient(args[0]), args[1], args[2], EvalPrompts.select(test, n), replyToLabel(train));
        System.out.print(format(rep));
    }
}
