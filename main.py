from process.train import train
from process.generate import generate
from process.eval import eval
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python main.py")

    sub_parsers = parser.add_subparsers(metavar="ACTION", help="the program action")
    parser_train = sub_parsers.add_parser(name="train", help="Training diffusion model")
    parser_gen = sub_parsers.add_parser(name="gen", help="Generate images")
    parser_eval = sub_parsers.add_parser(name="eval", help="Evaluate diffusion model")

    # dataset settings
    _ = parser.add_argument(
        "-D",
        type=str,
        default="MNIST",
        metavar="str",
        help="the dataset which is used for diffusion model",
        dest="dataset_name",
    )
    _ = parser.add_argument(
        "--ds-path",
        type=str,
        default="./data",
        metavar="str",
        help="the path to dataset",
        dest="dataset_path",
    )

    # model learning type
    _ = parser.add_argument(
        "-MMT",
        "--model-mean-type",
        type=str,
        default="eps",
        choices=["xp", "xs", "eps"],
        metavar="str",
        help="model mean type, the output that the model learned. Options: [xp(x_prev), xs(x_start), ep(epsilon)]",
        dest="model_mean_type",
    )
    _ = parser.add_argument(
        "-MVT",
        "--model-var-type",
        type=str,
        default="fl",
        choices=["ln", "fs", "fl"],
        metavar="str",
        help="model variance type, the variance which is used in denoising process",
        dest="model_var_type",
    )

    # diffusion backbone model
    _ = parser.add_argument(
        "-MPP",
        "--model-param-path",
        type=str,
        default="./param",
        metavar="str",
        help="the model param path which is used in diffusion model",
        dest="model_param_path",
    )
    _ = parser.add_argument(
        "-M",
        type=str,
        default="unet",
        metavar="str",
        choices=["unet"],
        help="the model which is used in diffusion model",
        dest="model_name",
    )

    # DDPM
    _ = parser.add_argument(
        "-DM",
        type=str,
        default="DDPM",
        choices=["DDPM", "DDIM"],
        metavar="str",
        help="the diffusion method which is used in this program",
        dest="diffusion_model_name",
    )

    _ = parser.add_argument(
        "-NS",
        type=str,
        default="lin",
        choices=["lin", "cos"],
        metavar="str",
        help="the noise scheduler",
        dest="noise_schedule",
    )
    _ = parser.add_argument(
        "-SS",
        type=str,
        default="unf",
        choices=["unf", "lsm"],
        metavar="str",
        help="the schedule sampler",
        dest="schedule_sampler"
    )
    _ = parser.add_argument(
        "-TSR",
        "--timestep-respacing",
        type=str,
        default="",
        metavar="str",
        dest="timestep_respacing",
        help="timestep respacing setting used for ddim",
    )
    _ = parser.add_argument(
        "-RTS",
        "--rescale-timesteps",
        action="store_true",
        dest="rescale_timesteps",
        help="rescale timesteps or not"   
    )

    # Diffusion Backbone Model Settings
    _ = parser.add_argument(
        "-MC",
        "--model-channels",
        type=int,
        default=32,
        metavar="int",
        help="the number of base channels which is used in the backbone",
    )
    _ = parser.add_argument(
        "-NCM",
        "--num-channels-multi",
        default=[1, 2, 2],
        nargs="+",
        metavar="int",
        help="the multiply number which is used to multiply the num_channels to build the resnet block",
    )
    _ = parser.add_argument(
        "-DFS",
        "--diffusion-steps",
        type=int,
        default=1000,
        metavar="int",
        help="the number of the diffusion steps",
    )
    _ = parser.add_argument(
        "-NRB",
        "--num-res-blocks",
        type=int,
        default=2,
        metavar="int",
        help="the number of the resnet blocks which is used in an encoder or a decoder",
    )
    _ = parser.add_argument(
        "-AR",
        "--attention-resolutions",
        default=[2, 4],
        nargs="*",
        metavar="int",
        help="the attention resolutions which are used in the medium encoders or decoders",
    )
    _ = parser.add_argument(
        "-DR",
        "--dropout-rate",
        type=float,
        default=0.0,
        metavar="float",
        help="the dropout rate",
    )
    _ = parser.add_argument(
        "--no-conv-resample",
        action="store_false",
        default=True,
        help="use conv layer to upsample or not",
        dest="use_conv_resample",
    )
    _ = parser.add_argument(
        "-NH",
        "--num-heads",
        type=int,
        default=1,
        metavar="int",
        help="number of heads in attention blocks",
        dest="num_heads"
    )

    _ = parser.add_argument(
        "--seed",
        type=int,
        default=20260114,
        metavar="int",
        help="seed",
        dest="seed"
    )

    # Training Settings
    _ = parser_train.add_argument(
        "-TE", "--train-epoch", type=int, default=100, metavar="int", help="epoch"
    )
    _ = parser_train.add_argument(
        "-TBS",
        "--train-batch-size",
        type=int,
        default=128,
        metavar="int",
        help="batch size",
    )
    _ = parser_train.add_argument(
        "-TLR",
        "--train-learning-rate",
        type=float,
        default=0.0001,
        metavar="int",
        help="learning rate",
    )
    _ = parser_train.add_argument(
        "-TR",
        "--train-resume",
        action="store_true",
        default=False,
        help="Resume training or not",
    )
    parser_train.set_defaults(func=train)

    # Sampling Settings
    _ = parser_gen.add_argument(
        "-GBS", "--gen-batch-size", type=int, default=128, metavar="int"
    )
    _ = parser_gen.add_argument(
        "-GIN", "--gen-image-number", type=int, default=100, metavar="int"
    )
    _ = parser_gen.add_argument(
        "-GIP", "--gen-image-path", type=str, default="./sample_image", metavar="str"
    )
    _ = parser_gen.add_argument(
        "-TE", "--train-epoch", type=int, default=100, metavar="int", help="train epoch"
    )
    _ = parser_gen.add_argument(
        "-TBS",
        "--train-batch-size",
        type=int,
        default=128,
        metavar="int",
        help="train batch size",
    )
    _ = parser_gen.add_argument(
        "-TLR",
        "--train-learning-rate",
        type=float,
        default=0.0001,
        metavar="int",
        help="train learning rate",
    )
    
    parser_gen.set_defaults(func=generate)

    # Eval Settings
    _ = parser_eval.add_argument(
        "-BS",
        "--batch-size",
        type=int,
        default=128,
        metavar="int",
        help="batch size" ,
        dest="batch_size",
    )
    _ = parser_eval.add_argument(
        "-LR",
        "--learning-rate",
        type=float,
        default=0.0001,
        metavar="float",
        help="learning rate",
        dest="learning_rate",
    )
    _ = parser_eval.add_argument(
        "-TE",
        "--train-epoch",
        type=int,
        default=10,
        metavar="int",
        help="train epoch",
        dest="train_epoch",
    )

    # evaluation settings
    _ = parser_eval.add_argument(
        "--num-gen-images",
        type=int,
        default=-1,
        metavar="int",
        help="number of generated images",
        dest="number_of_gen_images"
    )
    
    _ = parser_eval.add_argument(
        "--gen-batch-size",
        type=int,
        default=-1,
        metavar="int",
        help="generating batch size",
        dest="generate_batch_size"     
    )
    
    _ = parser_eval.add_argument(
        "--eval-model",
        type=str,
        required=True,
        metavar="str",
        help="the feature extraction model",
        dest="eval_model"
    )
    
    _ = parser_eval.add_argument(
        "--result-path",
        type=str,
        default="./exp_results",
        metavar="str",
        help="the evaluation result path",
        dest="result_path"
    )
    
    _ = parser_eval.add_argument(
        "--sample-img-path",
        type=str,
        default="./sample_images",
        metavar="str",
        help="the path to all generated images",
        dest="sample_image_path"
    )
    
    _ = parser_eval.add_argument(
        "--no-regen",
        action="store_true",
        help="use existed images or not",
        dest="no_regenerate"
    )
    parser_eval.set_defaults(func=eval)

    args = parser.parse_args()
    args.func(args)
