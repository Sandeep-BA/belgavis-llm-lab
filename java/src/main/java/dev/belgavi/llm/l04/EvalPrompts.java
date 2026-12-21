// Author: Sandeep Belgavi
package dev.belgavi.llm.l04;

import dev.belgavi.llm.l03.Row;
import java.util.Comparator;
import java.util.List;
import java.util.stream.IntStream;

/** The fixed comparison set. Python twin: {@code data.eval_prompts}. */
public final class EvalPrompts {
    private EvalPrompts() {}

    /** {@code n} rows spread evenly over the rows sorted by id; the same rows on every run. */
    public static List<Row> select(List<Row> test, int n) {
        List<Row> sorted = test.stream().sorted(Comparator.comparing(Row::id)).toList();
        if (sorted.size() <= n) return sorted;
        return IntStream.range(0, n).mapToObj(i -> sorted.get((int) ((long) i * sorted.size() / n))).toList();
    }
}
