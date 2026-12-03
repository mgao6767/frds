// A dataset panel for the end-to-end tests (e2e/features_test.py), which
// copy it into the test's plugin folder. It reads the first numeric column
// and the first text column of the open dataset, shows what it got, and
// offers a button that shows a cell in the grid.
export function activate(api) {
  api.registerDatasetPanel({
    id: "columns",
    title: "Column test",
    async mount(element, ctx) {
      const numeric = ctx.dataset.columns.find((c) => /INT|DOUBLE|DECIMAL|FLOAT|DATE/.test(c.dtype));
      const text = ctx.dataset.columns.find((c) => c.dtype === "VARCHAR");
      const names = [numeric, text].filter(Boolean).map((c) => c.name);
      const data = await ctx.readColumns(names);
      const out = document.createElement("div");
      out.className = "test-columns";
      const nums = numeric ? data.numbers[numeric.name] : new Float64Array();
      let sum = 0;
      for (const v of nums) if (!Number.isNaN(v)) sum += v;
      out.dataset.rows = String(data.rows);
      out.dataset.sum = String(sum);
      out.dataset.first = String(nums[0]);
      out.dataset.text = text ? String(data.texts[text.name][0]) : "";
      out.textContent = `${data.rows} rows; ${numeric?.name} sums to ${sum}`;
      const button = document.createElement("button");
      button.textContent = "Show row 5";
      button.onclick = () => ctx.showCell(5, numeric?.name);
      element.append(out, button);
      return { dispose: () => element.replaceChildren() };
    },
  });
}
