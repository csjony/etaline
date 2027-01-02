import * as ort from "onnxruntime-web/wasm";

ort.env.wasm.numThreads = 1; // GitHub Pages can't send the headers threads need

export class Model {
  private constructor(private session: ort.InferenceSession) {}

  static async load(url: string): Promise<Model> {
    return new Model(await ort.InferenceSession.create(url, { executionProviders: ["wasm"] }));
  }

  async predict(rows: number[][]): Promise<Float32Array> {
    // One at a time, as the API does: the int8 model's answer shifts with whatever else is in the batch.
    const out = new Float32Array(rows.length);
    for (const [i, row] of rows.entries()) {
      const x = new ort.Tensor("float32", Float32Array.from(row), [1, row.length]);
      const y = await this.session.run({ [this.session.inputNames[0]!]: x });
      out[i] = (y[this.session.outputNames[0]!]!.data as Float32Array)[0]!;
    }
    return out;
  }
}
