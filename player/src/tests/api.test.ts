import { describe, expect, it } from "vitest";
import { type JobView, waitForJob } from "../api";
import { stageText } from "../controls/library";

describe("job polling (Phase 9)", () => {
  it("polls until done and reports every stage", async () => {
    const stages = ["queued", "separating", "transcribing", "beats", "hands", "export", "done"];
    let i = 0;
    const fake = async (id: string): Promise<JobView> => {
      const stage = stages[Math.min(i++, stages.length - 1)];
      return { id, stage, status: stage === "done" ? "done" : "running", step: i - 1, steps: 6 };
    };
    const seen: string[] = [];
    const end = await waitForJob("s", (j) => seen.push(j.stage), fake, 0);
    expect(end.status).toBe("done");
    expect(seen).toEqual(stages);
  });

  it("stops on error and shows the reason", async () => {
    const fake = async (id: string): Promise<JobView> => ({ id, stage: "separating", status: "error", error: "boom" });
    const end = await waitForJob("s", () => {}, fake, 0);
    expect(stageText(end)).toBe("Failed: boom");
  });

  it("progress text", () => {
    expect(stageText({ id: "a", status: "running", stage: "beats", step: 3, steps: 6, seconds: 12 })).toBe(
      "beats (3/6), 12 s",
    );
    expect(stageText({ id: "a", status: "done", stage: "done", seconds: 40 })).toBe("Done in 40 s");
  });
});
