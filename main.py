import torch
import hydra
from pipelines.pipeline import InferencePipeline
from mouth_it import MouthIt


@hydra.main(version_base=None, config_path="hydra_configs", config_name="default")
def main(cfg):
    app = MouthIt(corrector=cfg.corrector, mode=cfg.mode, mic=cfg.mic)

    # load the lip-reading model (not needed in audio-only mode)
    if app.use_lips:
        app.vsr_model = InferencePipeline(
            cfg.config_filename, device=torch.device(f"cuda:{cfg.gpu_idx}" if torch.cuda.is_available(
            ) and cfg.gpu_idx >= 0 else "cpu"), detector=cfg.detector, face_track=True)

    print("\n\033[48;5;22m\033[97m\033[1m MODEL LOADED SUCCESSFULLY! \033[0m\n")

    # start the webcam video capture
    app.start_webcam()


if __name__ == '__main__':
    main()
