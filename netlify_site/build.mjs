import {copyFile, mkdir, readFile, writeFile} from "node:fs/promises";
import {dirname, join} from "node:path";
import {fileURLToPath} from "node:url";
import {gzipSync} from "node:zlib";

const root = fileURLToPath(new URL("../", import.meta.url));
const output = process.argv[2] ?? join(root, "netlify_publish");
const galleries = {
  final_presentation_website: ["index.html", "presentation.css", "presentation.js", "plot3d.js", "cross_market_data.js", "latent_data.js", "holdout_metrics.csv"],
  market_envelopes: ["index.html", "historical.html", "gallery.css", "forecast_view.css", "joint_forecast.css", "data.js", "forecast_paths.js", "student_mixture.js", "interval_baseline.js", "interval_benchmark.js", "market_dependence.js", "joint_forecast.js", "forecast_view.js", "distribution.js", "gallery.js"],
  envelope_forecasts: ["index.html", "data.js", "gallery.js", "metrics.csv", "predictions.csv"],
  transformer_comparison: ["index.html", "data.js", "gallery.js", "test_mse.csv", "block_predictions.csv", "model_selection.csv"],
};
const limit = 10_000_000;
await mkdir(output, {recursive: true});
await copyFile(join(root, "netlify_site", "index.html"), join(output, "index.html"));
await copyFile(join(root, "netlify_site", "load-data.js"), join(output, "load-data.js"));

for (const [directory, files] of Object.entries(galleries)) {
  const assets = new Map();
  const pages = [];
  for (const name of files) {
    const content = await readFile(join(root, directory, name));
    if (name.endsWith(".html")) {
      pages.push([name, content.toString("utf8")]);
      continue;
    }
    if (content.length < limit) {
      await save(join(directory, name), content);
      continue;
    }
    if (name.endsWith(".csv")) {
      assets.set(name, `https://raw.githubusercontent.com/CHCICH/Self_Supervised_Alpha_Trend_Distribution_Perdictor/main/${directory}/${name}`);
      continue;
    }
    const compressed = gzipSync(content);
    const parts = [];
    for (let start = 0; start < compressed.length; start += limit - 1) {
      const part = `${name}.${parts.length}.gz`;
      parts.push(part);
      await save(join(directory, part), compressed.subarray(start, start + limit - 1));
    }
    assets.set(name, parts.join(" "));
  }
  for (const [name, original] of pages) {
    let page = original;
    const tags = /<script defer src="([^"]+)"><\/script>/g;
    if ([...page.matchAll(tags)].some(([, src]) => assets.get(src)?.endsWith(".gz"))) {
      page = page.replace(tags, (_, src) => `<script data-gallery-src="${assets.get(src) ?? src}"></script>`);
      page = page.replace("</head>", '<script defer src="../load-data.js"></script>\n</head>');
    }
    page = page.replace(/<a href="([^"/]+\.csv)">([^<]+)<\/a>/g, (link, src, title) => {
      const filename = assets.get(src);
      return filename ? `<a href="${filename}">${title} (GitHub)</a>` : link;
    });
    await save(join(directory, name), page);
  }
}

async function save(file, content) {
  const destination = join(output, file);
  await mkdir(dirname(destination), {recursive: true});
  await writeFile(destination, content);
}
