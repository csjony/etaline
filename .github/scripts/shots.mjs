// README screenshots, failing if the page doesn't show what it should.
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";

const [url, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1360, height: 900 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => m.type() === "error" && errors.push(`console: ${m.text()}`));
try {
  await page.goto(url);
  await page.locator("#mins").filter({ hasText: /\d+ min/ }).waitFor({ timeout: 60_000 });
  const before = await page.textContent("#mins");
  await page.selectOption("select[name=zone]", "Airport Park");
  await page.locator("input[name=distance]").fill("7.5");
  await page.locator("input[name=rain]").check();
  await page.waitForFunction((b) => document.querySelector("#mins")?.textContent !== b, before);
  await page.getByText("int8 says").waitFor();
  await page.screenshot({ path: `${out}/predict.png` });

  await page.getByRole("tab", { name: "Model registry" }).click();
  await page.getByText("champion").first().waitFor();
  await page.getByText("blocked").waitFor();
  await page.screenshot({ path: `${out}/registry.png` });

  await page.getByRole("tab", { name: "Quantization" }).click();
  await page.getByRole("button", { name: "Run the benchmark" }).click();
  await page.getByText("Average difference between the two").waitFor({ timeout: 60_000 });
  await page.screenshot({ path: `${out}/quantization.png` });

  await page.getByRole("tab", { name: "SLOs" }).click();
  await page.locator("svg.chart").waitFor();
  await page.getByText("requests/s").waitFor();
  await page.screenshot({ path: `${out}/slo.png`, fullPage: true });

  await page.getByRole("tab", { name: "Infrastructure" }).click();
  await page.getByText("resources in the stack").waitFor();
  await page.screenshot({ path: `${out}/infra.png` });

  if (errors.length) throw new Error("errors on the page");
  await browser.close();
} catch (e) {
  console.error(e);
  console.error("page errors:", errors);
  console.error("page text:", (await page.textContent("body").catch(() => "")).slice(0, 800));
  process.exit(1);
}
