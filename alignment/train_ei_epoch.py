from alignment.train_grpo import parse_args, run_grpo_training


if __name__ == "__main__":
    args = parse_args()
    args.wandb_run_name = args.wandb_run_name.replace("grpo", "expert-iteration-epoch")
    args.loss_type = "reinforce_with_baseline"
    run_grpo_training(args)
