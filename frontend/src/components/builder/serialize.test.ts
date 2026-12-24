import { describe, expect, it } from "vitest";
import type { Edge } from "@xyflow/react";
import payload from "../../../../tests/fixtures/canvas_dag.json";
import { serializeDag, slugify } from "./serialize";
import type { BuilderNode, BuilderNodeData } from "./types";

function node(id: string, data: BuilderNodeData): BuilderNode {
  return { id, type: data.kind, position: { x: 0, y: 0 }, data };
}

function edge(source: string, target: string, port?: string): Edge {
  return { id: `${source}-${target}-${port}`, source, target, sourceHandle: port, targetHandle: port };
}

describe("serializeDag", () => {
  it("produces the payload the backend test loads", () => {
    const nodes = [
      node("in", { kind: "video_input", label: "Input" }),
      node("sr", { kind: "restore", label: "Upscale", restorer_name: "real_esrgan", params: { tile_size: 512 } }),
      node("par", {
        kind: "parallel",
        label: "Compare",
        branches: [
          { name: "gfpgan", restorer_steps: [["gfpgan_v14", { fidelity: 0.5 }]] },
          { name: "codeformer", restorer_steps: [["codeformer", {}]] },
        ],
      }),
      node("pick", { kind: "merge", label: "Pick", strategy: "select", select_index: 1 }),
      node("out", { kind: "video_output", label: "Output" }),
    ];
    const edges = [
      edge("in", "sr"), // no handle ids: falls back to the first port of each node
      edge("sr", "par", "chunks"),
      edge("in", "par", "meta"),
      edge("par", "pick", "branch_outputs"),
      edge("par", "pick", "meta"),
      edge("pick", "out", "chunks"),
      edge("pick", "out", "meta"),
    ];

    expect(serializeDag("restore-and-compare", "Restore and compare", nodes, edges)).toEqual(payload);
  });

  it("sends select_index only when the merge strategy uses it", () => {
    const blend = node("m", { kind: "merge", label: "Mix", strategy: "blend", select_index: 1 });

    expect(serializeDag("d", "d", [blend], []).nodes[0]).not.toHaveProperty("select_index");
  });
});

describe("slugify", () => {
  it.each([
    ["  My VHS / 1989 ", "my-vhs-1989"],
    ["???", "dag"],
  ])("turns %j into %j", (name, slug) => {
    expect(slugify(name)).toBe(slug);
  });
});
