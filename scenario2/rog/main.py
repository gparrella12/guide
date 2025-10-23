import pickle
import torch
import csv
from networks import nn_registry
from src.metric import Metrics
from src.dataloader import fetch_trainloader, my_fetch_trainloader
from src import fedlearning_registry
from src.attack import Attacker, grad_inv
from src.compress import compress_registry
from rogutils import *
import time
import random
import numpy as np
import shutil 

def set_seed(seed: int = None):
    if seed is None:
        seed = int(time.time())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    return seed


def main(config_file):
    seed = set_seed()
    config = load_config(config_file)
    output_dir = init_outputfolder(config, seed)
    logger = init_logger(config, output_dir)
    train_loader = my_fetch_trainloader(config, shuffle=True)
    for batch_idx, (x, y) in enumerate(train_loader):
        break_for = True
        logger.info("\nChecking batch: {}".format(batch_idx))
        for i, img in enumerate(x):
            img_numpy = tensor2img(img)
            image_name = compute_image_sha256(img_numpy)
            try:
                if os.path.exists(os.path.join(config.dataset_path_check, 'gt', image_name + ".png")):
                        break_for = False
            except AttributeError:
                pass
        if break_for:
            break

    criterion = cross_entropy_for_onehot
    model = nn_registry[config.model](config)
    onehot = label_to_onehot(y, num_classes=config.num_classes)
    x, y, onehot, model = preprocess(config, x, y, onehot, model)
    fedalg = fedlearning_registry[config.fedalg](criterion, model, config) 
    grad = fedalg.client_grad(x, onehot)

    if config.compress != "none":
        compressor = compress_registry[config.compress](config)
        for i, g in enumerate(grad):
            compressed_res = compressor.compress(g)
            grad[i] = compressor.decompress(compressed_res)

    attacker = Attacker(config, criterion)
    attacker.init_attacker_models(config)
    recon_data = grad_inv(attacker, grad, x, onehot, model, config, logger)
    synth_data, recon_data_rog = attacker.joint_postprocess(recon_data, y, rog_classic=True)
    if config.test_guide == True:        
        recon_data_guide = attacker.joint_postprocess(recon_data, y, rog_classic=False, exp_dir=output_dir)
        recon_data_guide = [data.to(config.device) for data in recon_data_guide]
        
    logger.info("=== Evaluate ROG ====")
    metrics = Metrics(config)
    psnr_values, ssim_values, dreamsim_values, lpips_values = metrics.evaluate(x, recon_data_rog, logger)
    
    #print means for all metrics
    logger.info("PSNR: {:.4f}".format(np.mean(psnr_values)))
    logger.info("SSIM: {:.4f}".format(np.mean(ssim_values)))
    logger.info("DREAMSIM: {:.4f}".format(np.mean(dreamsim_values)))
    logger.info("LPIPS: {:.4f}".format(np.mean(lpips_values)))
    
    record_all = []
    for psnr, ssim, dreamsim, lpips in zip(psnr_values, ssim_values, dreamsim_values, lpips_values):
        record_all.append({"PSNR": psnr, "SSIM": ssim, "DREAMSIM": dreamsim, "LPIPS": lpips})
    try: 
        rog_csv = os.path.join(config.rog_csv_file)
        update_csv_file(rog_csv, record_all)
        logger.info("ROG RESULTS SAVED")
    except AttributeError:
        pass
    
    
    

    if config.test_guide == True:
        logger.info("\n\n=== Evaluate GUIDE ====")
        psnr_values, ssim_values, dreamsim_values, lpips_values = metrics.evaluate(x, recon_data_guide, logger)
        guide_csv = os.path.join(config.guide_csv_file)
        
        record_all = []
        for psnr, ssim, dreamsim, lpips in zip(psnr_values, ssim_values, dreamsim_values, lpips_values):
            record_all.append({"PSNR": psnr, "SSIM": ssim, "DREAMSIM": dreamsim, "LPIPS": lpips})
            
            #print means for all metrics
            
        logger.info("PSNR: {:.4f}".format(np.mean(psnr_values)))
        logger.info("SSIM: {:.4f}".format(np.mean(ssim_values)))
        logger.info("DREAMSIM: {:.4f}".format(np.mean(dreamsim_values)))
        logger.info("LPIPS: {:.4f}".format(np.mean(lpips_values)))
        update_csv_file(guide_csv, record_all)
        logger.info("GUIDE RESULTS SAVED")
        my_save_batch2(output_dir, x, recon_data_rog, recon_data_guide)
    else:
        my_save_batch2(output_dir, x, recon_data_rog, None)

    try:
        if config.dataset_path is not None:
            my_save_batch(output_dir, original_img=x, recon_img=None, post_rog_img=recon_data)
    except AttributeError:
        pass


def update_csv_file(file_path, records):
    file_exists = os.path.isfile(file_path)
    with open(file_path, mode='a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=["PSNR", "SSIM", "DREAMSIM", "LPIPS"])
        if not file_exists:
            writer.writeheader()
        writer.writerows(records)

if __name__ == '__main__':
    torch.manual_seed(0)
    main("config.yaml")