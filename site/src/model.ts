import * as ort from "onnxruntime-web/wasm";

ort.env.wasm.numThreads = 1; // GitHub Pages can't send the headers threads need

export class Model {
  private constructor(private session: ort.InferenceSession) {}

  static async load(url: string): Promise<Model> {
    return new Model(await ort.InferenceSession.create(url, { executionProviders: ["wasm"] }));
  }

  async predict(rows: number[][]): Promise<Float32Array> {
    const width = rows[0]!.length;
    const x = new ort.Tensor("float32", Float32Array.from(rows.flat()), [rows.length, width]);
    const out = await this.session.run({ [this.session.inputNames[0]!]: x });
    return out[this.session.outputNames[0]!]!.data as Float32Array;
  }
}
