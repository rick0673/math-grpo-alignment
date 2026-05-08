from alignment.train_sft_step import parse_args, run_sft_experiment


if __name__ == "__main__":
    args = parse_args()
    args.wandb_run_name = args.wandb_run_name.replace("step", "epoch")
    run_sft_experiment(args)
