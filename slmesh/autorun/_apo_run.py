"""Runs in an interpreter that has agentlightning 0.3 with APO (APO is not part of Agent Lightning 1.0). Optimises the router's
instruction prompt: each rollout asks the router model for a node name and is paid the cached reward of that node, so no node is re-run.

stdin : {"base_url", "api_key", "router_model", "optimizer_model", "prompt", "train": [task], "val": [task], "out", "rounds", "beam",
         "branch"}   task = {"user": str, "route_rewards": {node: reward}, "invalid": float}
writes: {"prompt": best prompt} to spec["out"]
"""
import json
import re
import sys


def main() -> None:
    spec = json.load(sys.stdin)
    import multiprocessing
    if sys.platform != "win32":  # Agent Lightning 0.3 starts runners with a local function, which "spawn" (the macOS default) cannot pickle
        multiprocessing.set_start_method("fork", force=True)
    import agentlightning as agl
    from openai import AsyncOpenAI, OpenAI

    client = OpenAI(base_url=spec["base_url"], api_key=spec["api_key"])

    @agl.rollout
    def route(task, prompt_template: agl.PromptTemplate) -> float:  # APO matches the parameter name
        reply = client.chat.completions.create(model=spec["router_model"], temperature=0.0, max_tokens=24,
                                               messages=[{"role": "system", "content": prompt_template.template},
                                                         {"role": "user", "content": task["user"]}]).choices[0].message.content or ""
        name = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip().strip("\"'`*. \n")
        return float(task["route_rewards"].get(name, task["invalid"]))

    algo = agl.APO(AsyncOpenAI(base_url=spec["base_url"], api_key=spec["api_key"]), gradient_model=spec["optimizer_model"],
                   apply_edit_model=spec["optimizer_model"], beam_rounds=spec["rounds"], beam_width=spec["beam"],
                   branch_factor=spec["branch"])
    trainer = agl.Trainer(algorithm=algo, n_runners=1, initial_resources={"router_prompt": agl.PromptTemplate(
        template=spec["prompt"], engine="f-string")}, adapter=agl.TraceToMessages())
    trainer.fit(agent=route, train_dataset=spec["train"], val_dataset=spec["val"])
    with open(spec["out"], "w") as f:
        json.dump({"prompt": algo.get_best_prompt().template}, f)


if __name__ == "__main__":
    main()
