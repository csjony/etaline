import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import { describe, expect, it } from "vitest";
import fixture from "../src/fixture.json";
import { vector, type Row } from "../src/features";

const demo = JSON.parse(readFileSync("public/demo.json", "utf8"));

describe("the browser model matches Python", () => {
  it("builds the same feature vectors", () => {
    fixture.rows.forEach((r, i) => {
      const v = vector(r as unknown as Row, demo.zones);
      v.forEach((x, j) => expect(x).toBeCloseTo(fixture.vectors[i]![j]!, 5));
    });
  });

  it("gets the same predictions from the int8 model in onnxruntime-web", async () => {
    ort.env.wasm.numThreads = 1;
    const s = await ort.InferenceSession.create(readFileSync("public/model.int8.onnx"));
    for (const [i, row] of fixture.vectors.entries()) {
      const y = (await s.run({ X: new ort.Tensor("float32", Float32Array.from(row), [1, row.length]) })).variable!.data as Float32Array;
      expect(y[0]).toBeCloseTo(fixture.int8[i]!, 3);
    }
  });
});
