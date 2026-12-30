// Uses the page the way a visitor would, on a desktop and a phone, failing if anything is off, and takes the
// README's pictures: node shots.mjs <url> <folder>
import { chromium } from "playwright";
import { AxeBuilder } from "@axe-core/playwright";
import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";

const [url, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const browser = await chromium.launch();

// The first answer shows before the model has arrived, and matches what the model then says.
{
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
  let release;
  await page.route("**/*.wasm", async (r) => { await new Promise((go) => (release = go)); await r.continue(); });
  await page.goto(url);
  await page.locator("#mins", { hasText: /^\d+ min$/ }).waitFor({ timeout: 5000 });
  const before = await page.locator(".answer").innerText();
  while (!release) await page.waitForTimeout(50);
  release();
  await page.locator('#app[data-model="ready"]').waitFor({ timeout: 60_000 });
  assert.equal(await page.locator(".answer").innerText(), before, "the opening answer is the model's own");
  await page.context().close();
}

for (const [name, viewport] of [["desktop", { width: 1440, height: 900 }], ["phone", { width: 390, height: 844 }]]) {
  const context = await browser.newContext({ viewport, hasTouch: name === "phone" });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  const shot = (n, o) => name === "desktop" && page.screenshot({ path: `${out}/${n}.png`, ...o });
  const axe = async (where) => {
    const { violations } = await new AxeBuilder({ page }).analyze();
    assert.deepEqual(violations.map((v) => `${where}: ${v.id} ${v.nodes[0].target}`), []);
    assert.ok((await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)) <= 0, `${where}: no sideways scroll`);
  };
  const minutes = async () => parseInt(await page.locator("#mins").innerText(), 10);
  const settled = async (was) => { await page.waitForFunction((w) => parseInt(document.querySelector("#mins").textContent, 10) !== w, was); return minutes(); };

  await page.goto(url);
  await page.locator('#app[data-model="ready"]').waitFor({ timeout: 60_000 });
  const start = await minutes();
  await axe("map");
  await shot("map");

  // Drag the door out to the airport: another zone, farther, longer.
  const pin = await page.locator(".pin.door .drop").boundingBox();
  const city = await page.locator("#city").boundingBox();
  await page.mouse.move(pin.x + pin.width / 2, pin.y + pin.height * 0.4);
  await page.mouse.down();
  await page.mouse.move(city.x + city.width * 0.8, city.y + city.height * 0.3, { steps: 8 });
  await page.mouse.up();
  await page.locator("#where", { hasText: "Airport Park" }).waitFor();
  const far = await settled(start);
  assert.ok(far > start, `farther takes longer: ${start} then ${far}`);
  await page.getByText("Raining", { exact: true }).click();
  const wet = await settled(far);
  assert.ok(wet > far, `rain takes longer: ${far} then ${wet}`);
  await page.locator("#sooner", { hasText: "Dry weather" }).waitFor();
  await shot("rain");
  await page.locator(".pin.door").focus();
  const km = await page.locator("#where").innerText();
  await page.keyboard.press("ArrowDown");
  await page.waitForFunction((k) => document.querySelector("#where").innerText !== k, km);

  await page.getByRole("tab", { name: "Model registry" }).click();
  await page.getByText("blocked").waitFor();
  await axe("registry");
  await shot("registry");
  await page.getByRole("tab", { name: "Quantization" }).click();
  await page.getByRole("button", { name: "Run the benchmark" }).click();
  await page.getByText("Average difference between the two").waitFor({ timeout: 60_000 });
  await axe("quantization");
  await shot("quantization");
  await page.getByRole("tab", { name: "SLOs" }).click();
  await page.locator("svg.chart").waitFor();
  await page.getByText("requests/s").waitFor();
  await axe("slo");
  await shot("slo", { fullPage: true });
  await page.getByRole("tab", { name: "Infrastructure" }).click();
  await page.getByText("resources in the stack").waitFor();
  await axe("infra");
  await shot("infra");
  await page.getByRole("tab", { name: "Delivery map" }).click();
  await page.locator("#mins", { hasText: /\d+ min/ }).waitFor();
  assert.deepEqual(errors, []);
  console.log(`${name}: ${start} min, ${far} at the airport, ${wet} in the rain; every tab opens, no accessibility faults`);
  await context.close();
}
await browser.close();
