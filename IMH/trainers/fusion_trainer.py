from __future__ import absolute_import
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
import sys; sys.path.append('..')
from torch.optim.lr_scheduler import ReduceLROnPlateau
from models.fusion import Fusion
from models.ehr_models import LSTM
from models.cxr_models_original import CXRModels
from models.cxr_models_teacher import CXRModels_teacher   # added for teacher distillation
from .trainer import Trainer
import pandas as pd
import json
import random # to get the parameters weights
from models.cxr_models import CXRModels_RN10  # added for ensembling

import wandb  # added WeightsAndBiases


import numpy as np
from sklearn import metrics

# Knowledge distillation loss for multilabel scenario

import torch.nn.functional as F


# def get_loss_parameters(show=False):

#     alpha = random.randint(0, 10) / float(10)
#     print(alpha)

#     # Modality A weights
#     beta = random.randint(0, 10) / float(10)
#     print(beta)
#     if beta > 0.9:
#         gamma = 0.0
#     else:
#         gamma = random.randint(0, int((1 - beta) * 10)) / float(10)
#     print(gamma)

#     # Modality B weights
#     delta = random.randint(0, 10) / float(10)
#     print(delta)
#     if delta > 0.9:
#         epsilon = 0.0
#     else: 
#         epsilon = random.randint(0, int((1 - delta) * 10)) / float(10)
#     print(epsilon)

#     if show:
#         print('########## Loss parameters ########')
#         print('Alpha', alpha)
#         print('Beta', beta)
#         print('Gamma', gamma)
#         print('Delta', delta)
#         print('Epsilon', epsilon)
#         print('###################################')

#     return alpha, beta, gamma, delta, epsilon

class FusionTrainer(Trainer):
    def __init__(self, 
        train_dl, 
        val_dl, 
        args,
        test_dl=None
        ):

        super(FusionTrainer, self).__init__(args)
        self.epoch = 0 
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.args = args
        self.train_dl = train_dl
        self.val_dl = val_dl
        self.test_dl = test_dl

        # Student definition

        self.ehr_model = LSTM(input_dim=76, num_classes=args.num_classes, hidden_dim=args.dim, dropout=args.dropout, layers=args.layers).to(self.device)
        self.cxr_model = CXRModels_RN10(self.args, self.device).to(self.device)
        self.model = Fusion(args, self.ehr_model, self.cxr_model ).to(self.device)

        self.lr = args.lr
        print('Initial learning rate', self.lr)

        ##### ADDED #####
        self.counter = 0
        self.best_val = 0
        self.counter_ua = 0
        self.counter_ub = 0
        self.best_auroc_cxr_val = 0
        self.best_auroc_ehr_val = 0
        ################

        self.init_fusion_method()

        # Get parameters for the losses 
        #self.alpha, self.beta, self.gamma, self.delta, self.epsilon = get_loss_parameters(show=True)

        #################### Adding pool of UNI-MODAL CXRs for distillation

        self.cxr_model1 = CXRModels_teacher(self.args, self.device).to(self.device)
        self.state_path4 = '/scratch/ag9454/MF_new_inhospital_task/checkpoints/cxr_rad_full_lr_dot00005_BEST/best_checkpoint.pth.tar'
        checkpoint4 = torch.load(self.state_path4)

        weights = checkpoint4['state_dict']

        # The checkpoint also includes the weights for the EHR model, which are not expected weights for the ResNet_34
        # So I have to adapt what the model expects to what we have by readapting the keys to the expected names and 
        # their corresponding weights...
        for key in list(weights.keys()):
            if 'cxr_model.vision_backbone' in key:
                modified_key = key.split('.')[1:]
                modified_key = ".".join(modified_key)
                weights[modified_key] = weights[key]
                del weights[key]
                continue
            elif 'cxr_model.classifier.0' in key:
                modified_key = key.split('.')[2:]
                modified_key = ".".join(['classifier']+modified_key)
                weights[modified_key] = weights[key]
                del weights[key]
            else:
                del weights[key]

        self.cxr_model1.load_state_dict(weights)
        print(f'CXR teacher 1 loaded model checkpoint from {self.state_path4}')

        self.freeze(self.cxr_model1)

        # Loading CXR ResNet-18
        #self.args.vision_backbone = 'resnet18'   # only if model is different from resnet34

        self.cxr_model2 = CXRModels_teacher(self.args, self.device).to(self.device)
        self.state_path5 = '/scratch/ag9454/MF_new_inhospital_task/checkpoints/cxr_rad_full_lr_dot00005_2/best_checkpoint.pth.tar'
        checkpoint5 = torch.load(self.state_path5)

        weights = checkpoint5['state_dict']

        # The checkpoint also includes the weights for the EHR model, which are not expected weights for the ResNet_34
        # So I have to adapt what the model expects to what we have by readapting the keys to the expected names and 
        # their corresponding weights...
        for key in list(weights.keys()):
            if 'cxr_model.vision_backbone' in key:
                modified_key = key.split('.')[1:]
                modified_key = ".".join(modified_key)
                weights[modified_key] = weights[key]
                del weights[key]
                continue
            elif 'cxr_model.classifier.0' in key:
                modified_key = key.split('.')[2:]
                modified_key = ".".join(['classifier']+modified_key)
                weights[modified_key] = weights[key]
                del weights[key]
            else:
                del weights[key]

        self.cxr_model2.load_state_dict(weights)
        print(f'CXR teacher 2 loaded model checkpoint from {self.state_path5}')

        self.freeze(self.cxr_model2)

        # Loading CXR ResNet-10
        #self.args.vision_backbone = 'resnet34' # so the rest works well
        #self.cxr_model3 = CXRModels_RN10(self.args, self.device).to(self.device)

        self.cxr_model3 = CXRModels_teacher(self.args, self.device).to(self.device)
        self.state_path6 = '/scratch/ag9454/MF_new_inhospital_task/checkpoints/cxr_rad_full_lr_dot00001/best_checkpoint.pth.tar'
        checkpoint6 = torch.load(self.state_path6)

        weights = checkpoint6['state_dict']

        # The checkpoint also includes the weights for the EHR model, which are not expected weights for the ResNet_34
        # So I have to adapt what the model expects to what we have by readapting the keys to the expected names and 
        # their corresponding weights...
        for key in list(weights.keys()):
            if 'cxr_model.vision_backbone' in key:
                modified_key = key.split('.')[1:]
                modified_key = ".".join(modified_key)
                weights[modified_key] = weights[key]
                del weights[key]
                continue
            elif 'cxr_model.classifier.0' in key:
                modified_key = key.split('.')[2:]
                modified_key = ".".join(['classifier']+modified_key)
                weights[modified_key] = weights[key]
                del weights[key]
            else:
                del weights[key]

        self.cxr_model3.load_state_dict(weights)
        print(f'CXR teacher 3 loaded model checkpoint from {self.state_path6}')

        self.freeze(self.cxr_model3)

        self.cxr_ensemble = [self.cxr_model1, self.cxr_model2, self.cxr_model3]
        #print(self.cxr_ensemble)
        ##################### End pool of CXRs for distillation

        ##################### Adding pool of EHRs for distillation

        # Loading 2-layer LSTM
        self.args.layers = 4 # needed to load a model distinct from 2-layer Model, remove if default 2 layer

        self.ehr_model1 = LSTM(input_dim=76, num_classes=args.num_classes, hidden_dim=args.dim, dropout=args.dropout, layers=args.layers).to(self.device)
        self.state_path7 = '/scratch/ag9454/MF_new_inhospital_task/checkpoints/mortality/uni_ehr_all_4_layers_lr_00053985/best_checkpoint.pth.tar'
        checkpoint7 = torch.load(self.state_path7)

        weights = checkpoint7['state_dict']

        for key in list(weights.keys()):
           if 'ehr_model' in key:
               modified_key = key.split('.')[1:]
               modified_key = ".".join(modified_key)
               weights[modified_key] = weights[key]
               del weights[key]
               continue
           else:
               del weights[key]

        self.ehr_model1.load_state_dict(weights)
        print(f'EHR teacher 1 loaded model checkpoint from {self.state_path7}')

        self.freeze(self.ehr_model1)

        # Loading 3-layer LSTM 

        #self.args.layers = 3   # same as above

        self.ehr_model2 = LSTM(input_dim=76, num_classes=args.num_classes, hidden_dim=args.dim, dropout=args.dropout, layers=args.layers).to(self.device)
        self.state_path8 = '/scratch/ag9454/MF_new_inhospital_task/checkpoints/mortality/uni_ehr_all_4_layers_lr_00053985_2/best_checkpoint.pth.tar'
        checkpoint8 = torch.load(self.state_path8)

        weights = checkpoint8['state_dict']

        for key in list(weights.keys()):
           if 'ehr_model' in key:
               modified_key = key.split('.')[1:]
               modified_key = ".".join(modified_key)
               weights[modified_key] = weights[key]
               del weights[key]
               continue
           else:
               del weights[key]

        self.ehr_model2.load_state_dict(weights)
        print(f'EHR teacher 2 loaded model checkpoint from {self.state_path8}')

        self.freeze(self.ehr_model2)

        # Loading 4-layer LSTM
        #self.args.layers = 4  not needed now as it was done before, all EHR models are layer 4 LSTM

        self.ehr_model3 = LSTM(input_dim=76, num_classes=args.num_classes, hidden_dim=args.dim, dropout=args.dropout, layers=args.layers).to(self.device)
        self.state_path9 = '/scratch/ag9454/MF_new_inhospital_task/checkpoints/mortality/uni_ehr_all_4_layers_lr_00053985_3_BEST/best_checkpoint.pth.tar'
        checkpoint9 = torch.load(self.state_path9)

        weights = checkpoint9['state_dict']

        for key in list(weights.keys()):
           if 'ehr_model' in key:
               modified_key = key.split('.')[1:]
               modified_key = ".".join(modified_key)
               weights[modified_key] = weights[key]
               del weights[key]
               continue
           else:
               del weights[key]

        self.ehr_model3.load_state_dict(weights)
        print(f'EHR teacher 3 loaded model checkpoint from {self.state_path9}')

        self.freeze(self.ehr_model3)

        self.ehr_ensemble = [self.ehr_model1, self.ehr_model2, self.ehr_model3]
        #################### End pool of EHRs for distillation

        # to reestablish all args as they were
        self.args.vision_encoder = 'resnet34'
        self.args.layers = 2  

        self.loss = nn.BCELoss()

        #self.optimizer = optim.Adam(self.model.parameters(), args.lr, betas=(0.9, self.args.beta_1))
        self.optimizer = optim.Adam([{'params': self.model.ehr_model.parameters(), 'name':'EHR'},
                                    {'params': self.model.cxr_model.parameters(), 'name': 'CXR'},
                                    {'params': self.model.projection.parameters(), 'name': 'FUS_PROJ'},   # maybe consider it CXR encoder (try adjusting lr)
                                    {'params': self.model.lstm_fusion_layer.parameters(), 'name':'FUS_LSTM'},   # fusion
                                    {'params': self.model.lstm_fused_cls.parameters(), 'name': 'FUS_LSTM_CLS'},  # fusion 
                                    {'params': self.model.fused_cls.parameters(), 'name': 'FUS_CLS'}],   # fusion
                                    args.lr, betas=(0.9, self.args.beta_1))
        print('Model parameters - PARAMS')
        print('========================')
        print('EHR', sum(p.numel() for p in self.model.ehr_model.parameters() if p.requires_grad))
        print('CXR', sum(p.numel() for p in self.model.cxr_model.parameters() if p.requires_grad))
        print('FUS1', sum(p.numel() for p in self.model.projection.parameters() if p.requires_grad))
        print('FUS2', sum(p.numel() for p in self.model.lstm_fusion_layer.parameters() if p.requires_grad))
        print('FUS3', sum(p.numel() for p in self.model.lstm_fused_cls.parameters() if p.requires_grad))
        print('FUS4', sum(p.numel() for p in self.model.fused_cls.parameters() if p.requires_grad))
        

        print('Total', sum([sum(p.numel() for p in self.model.ehr_model.parameters() if p.requires_grad),
                  sum(p.numel() for p in self.model.cxr_model.parameters() if p.requires_grad),
                  sum(p.numel() for p in self.model.projection.parameters() if p.requires_grad),
                  sum(p.numel() for p in self.model.lstm_fusion_layer.parameters() if p.requires_grad),
                  sum(p.numel() for p in self.model.lstm_fused_cls.parameters() if p.requires_grad),
                  sum(p.numel() for p in self.model.fused_cls.parameters() if p.requires_grad)]))
        print('========================')
        ##########
        self.load_state()
        print(self.ehr_model)
        print(self.optimizer)
        print(self.loss)
        # self.scheduler = ReduceLROnPlateau(self.optimizer, factor=0.5, patience=10, mode='min')
        
        ##################### Added for distillation
        ##################### Teacher
        print('=== MODELS ====')
        #print(self.model)
        student_total, student_trainable = sum(p.numel() for p in self.model.parameters()), sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('Fusion STUDENT parameters: ', student_total, '=> Trainable: ', student_trainable)
        # teacher_total, teacher_trainable = sum(p.numel() for p in self.teacher_model1.parameters()), sum(p.numel() for p in self.teacher_model1.parameters() if p.requires_grad)
        # print('Fusion teacher 1 parameters: ', teacher_total, '=> Trainable: ', teacher_trainable)
        # teacher_total, teacher_trainable = sum(p.numel() for p in self.teacher_model2.parameters()), sum(p.numel() for p in self.teacher_model2.parameters() if p.requires_grad)
        # print('Fusion teacher 2 parameters: ', teacher_total, '=> Trainable: ', teacher_trainable)
        # teacher_total, teacher_trainable = sum(p.numel() for p in self.teacher_model3.parameters()), sum(p.numel() for p in self.teacher_model3.parameters() if p.requires_grad)
        # print('Fusion teacher 3 parameters: ', teacher_total, '=> Trainable: ', teacher_trainable)
        # print('===============')
        # cxr_total, cxr_trainable = sum(p.numel() for p in self.teacher_model1.cxr_model.parameters()), sum(p.numel() for p in self.teacher_model1.cxr_model.parameters() if p.requires_grad)
        # print('CXR fusion teacher 1 parameters: ', cxr_total, '=> Trainable: ', cxr_trainable)
        # cxr_total, cxr_trainable = sum(p.numel() for p in self.teacher_model2.cxr_model.parameters()), sum(p.numel() for p in self.teacher_model2.cxr_model.parameters() if p.requires_grad)
        # print('CXR fusion teacher 2 parameters: ', cxr_total, '=> Trainable: ', cxr_trainable)
        # cxr_total, cxr_trainable = sum(p.numel() for p in self.teacher_model3.cxr_model.parameters()), sum(p.numel() for p in self.teacher_model3.cxr_model.parameters() if p.requires_grad)
        # print('CXR fusion teacher 3 parameters: ', cxr_total, '=> Trainable: ', cxr_trainable)
        # print('===============')
        # ehr_total, ehr_trainable = sum(p.numel() for p in self.teacher_model1.ehr_model.parameters()), sum(p.numel() for p in self.teacher_model1.ehr_model.parameters() if p.requires_grad)
        # print('EHR fusion teacher 1 parameters: ', ehr_total, '=> Trainable: ', ehr_trainable)
        # ehr_total, ehr_trainable = sum(p.numel() for p in self.teacher_model2.ehr_model.parameters()), sum(p.numel() for p in self.teacher_model2.ehr_model.parameters() if p.requires_grad)
        # print('EHR fusion teacher 2 parameters: ', ehr_total, '=> Trainable: ', ehr_trainable)
        # ehr_total, ehr_trainable = sum(p.numel() for p in self.teacher_model3.ehr_model.parameters()), sum(p.numel() for p in self.teacher_model3.ehr_model.parameters() if p.requires_grad)
        # print('EHR fusion teacher 3 parameters: ', ehr_total, '=> Trainable: ', ehr_trainable)
        print('===============')
        cxr_student_total, cxr_student_trainable = sum(p.numel() for p in self.model.cxr_model.parameters()), sum(p.numel() for p in self.model.cxr_model.parameters() if p.requires_grad)
        print('CXR STUDENT parameters: ', cxr_student_total, '=> Trainable: ', cxr_student_trainable)
        cxr_total, cxr_trainable = sum(p.numel() for p in self.cxr_model1.parameters()), sum(p.numel() for p in self.cxr_model1.parameters() if p.requires_grad)
        print('CXR teacher 1 parameters: ', cxr_total, '=> Trainable: ', cxr_trainable)
        cxr_total, cxr_trainable = sum(p.numel() for p in self.cxr_model2.parameters()), sum(p.numel() for p in self.cxr_model2.parameters() if p.requires_grad)
        print('CXR teacher 2 parameters: ', cxr_total, '=> Trainable: ', cxr_trainable)
        cxr_total, cxr_trainable = sum(p.numel() for p in self.cxr_model3.parameters()), sum(p.numel() for p in self.cxr_model3.parameters() if p.requires_grad)
        print('CXR teacher 3 parameters: ', cxr_total, '=> Trainable: ', cxr_trainable)
        print('===============')
        ehr_student_total, ehr_student_trainable = sum(p.numel() for p in self.model.ehr_model.parameters()), sum(p.numel() for p in self.model.ehr_model.parameters() if p.requires_grad)
        print('EHR STUDENT parameters: ', ehr_student_total, '=> Trainable: ', ehr_student_trainable)
        ehr_total, ehr_trainable = sum(p.numel() for p in self.ehr_model1.parameters()), sum(p.numel() for p in self.ehr_model1.parameters() if p.requires_grad)
        print('EHR teacher 1 parameters: ', ehr_total, '=> Trainable: ', ehr_trainable)
        ehr_total, ehr_trainable = sum(p.numel() for p in self.ehr_model2.parameters()), sum(p.numel() for p in self.ehr_model2.parameters() if p.requires_grad)
        print('EHR teacher 2 parameters: ', ehr_total, '=> Trainable: ', ehr_trainable)
        ehr_total, ehr_trainable = sum(p.numel() for p in self.ehr_model3.parameters()), sum(p.numel() for p in self.ehr_model3.parameters() if p.requires_grad)
        print('EHR teacher 3 parameters: ', ehr_total, '=> Trainable: ', ehr_trainable)
        print('===============')
        ##################### End of added for distillation
        #####################

        #print(self.teacher_model)

        self.best_auroc = 0
        self.best_stats = None
        # self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, 0.99) 
        #################### Modified part below
        #self.epochs_stats = {'loss train': [], 'loss val': [], 'auroc val': [], 'loss align train': [], 'loss align val': []} #original line
        self.epochs_stats = {'loss train': [], 
                             'loss cxr train': [],  # supervised signal
                             'loss ehr train': [],  # supervised signal
                             'loss fusion train': [],  # supervised signal
                             'loss uni ehr kd train': [],  # uni-modal encoders signal
                             'loss uni cxr kd train': [],  # uni-modal encoders signal
                             'loss fusion kd train': [],  # multimodal fusion signal
                             'loss fusion cxr kd train': [],  #multimodal cxr signal
                             'loss fusion ehr kd train': [],  # multimodal ehr signal
                             'auroc train': [],
                             'auroc cxr train': [],
                             'auroc ehr train': [],
                             'loss val': [], 
                             'loss ehr val': [], 
                             'loss cxr val': [], 
                             #'loss fusion val': [],
                             'auroc val': [],
                             'auroc cxr val': [], 
                             'auroc ehr val': [],  
                             'loss align train': [], 
                             'loss align val': [],
                             'loss cxr ehr kd train': [],
                             'lr ehr': [],
                             'lr cxr': [],
                             'lr fusion': [],
                             'lr': [],
                             'u_a': [],
                             'u_b': [],
                             'd_ab': []
                             } 
        #################### End of modified part

    def init_fusion_method(self):

        '''
        for early fusion
        load pretrained encoders and 
        freeze both encoders
        ''' 

        if self.args.load_state_ehr is not None:
            self.load_ehr_pheno(load_state=self.args.load_state_ehr)
        if self.args.load_state_cxr is not None:
            self.load_cxr_pheno(load_state=self.args.load_state_cxr)
        
        if self.args.load_state is not None:
            self.load_state()


        if 'uni_ehr' in self.args.fusion_type:
            self.freeze(self.model.cxr_model)
        elif 'uni_cxr' in self.args.fusion_type:
            self.freeze(self.model.ehr_model)
        elif 'late' in self.args.fusion_type:
            self.freeze(self.model)
        elif 'early' in self.args.fusion_type:
            self.freeze(self.model.cxr_model)
            self.freeze(self.model.ehr_model)
        elif 'lstm' in self.args.fusion_type:
            # self.freeze(self.model.cxr_model)
            # self.freeze(self.model.ehr_model)
            pass

    def train_epoch(self, run_params):
        print(f'starting train epoch {self.epoch}')
        epoch_loss = 0
        ################################# Modified part here
        epoch_cxr_loss = 0
        epoch_fusion_loss = 0
        epoch_ehr_loss = 0

        epoch_kd_fusion_ehr_loss = 0
        epoch_kd_fusion_cxr_loss = 0
        epoch_kd_fusion_loss = 0

        epoch_kd_uni_ehr_loss = 0
        epoch_kd_uni_cxr_loss = 0

        epoch_modality_difference_loss = 0
        ################################# Modified part here
        epoch_loss_align = 0
        outGT = torch.FloatTensor().to(self.device)
        outPRED = torch.FloatTensor().to(self.device)
        ################################# Modified part here
        cxrPRED = torch.FloatTensor().to(self.device)
        ehrPRED = torch.FloatTensor().to(self.device)
        ################################# End of modified part here
        ################################# Modified part here
        ehrLR = torch.FloatTensor().to(self.device)
        cxrLR = torch.FloatTensor().to(self.device)
        fusionLR = torch.FloatTensor().to(self.device)
        ################################# End of modified part here
        student_CXR = torch.FloatTensor().to(self.device)
        cxr_teacher_1 = torch.FloatTensor().to(self.device)
        cxr_teacher_2 = torch.FloatTensor().to(self.device)
        cxr_teacher_3 = torch.FloatTensor().to(self.device)
        student_EHR = torch.FloatTensor().to(self.device)
        # ehr_teacher_1 = torch.FloatTensor().to(self.device)
        # ehr_teacher_2 = torch.FloatTensor().to(self.device)
        # ehr_teacher_3 = torch.FloatTensor().to(self.device)
        p_cxr_student_acc = torch.FloatTensor().to(self.device)
        p_cxr_teachers_acc = torch.FloatTensor().to(self.device)
        ################################# End of modified part here

        # if self.epoch == 1:
        #     self.lr = run_params.lrate
        #     print('Learning rate', self.lr)
        #     delta_weight = run_params.delta_weight
        # #####
        # print('In train', self.lr)
        # print('In train', delta_weight)
        
        # ### START OF THE BLOCK 
        # # ADJUSTING LR BASED ON LAST VALIDATION
        # print('Scheduler on validation AUROC before training round...')
        # with open(f'{self.args.save_dir}/epoch_stats.json', "r") as outfile:  # reading last validation measure
        #             json_file = json.load(outfile)
        #             auroc_cxr_val = json_file['auroc cxr val'][-1]
        #             auroc_ehr_val = json_file['auroc ehr val'][-1]
        #             auroc_val = json_file['auroc val'][-1]
        #             # if self.epoch != 1:
        #             #     previous_auroc_val = json_file['auroc val'][-2]

        #             # if self.epoch != 1:
        #             #     prev_ua = json_file['u_a'][-1]
        #             #     prev_ub = json_file['u_b'][-1]
        #             #     prev_d_ab = json_file['d_ab'][-1]

        # print('last auroc_cxr_val', auroc_cxr_val)
        # print('last auroc_ehr_val', auroc_ehr_val)
        # print('last auroc_val', auroc_val)

        # u_a = (auroc_cxr_val - auroc_val) / auroc_cxr_val
        # u_b = (auroc_ehr_val - auroc_val) / auroc_ehr_val

        # print('U_A v', u_a) 
        # print('U_B v', u_b)
        # d_ab = u_a - u_b
        # print('Distance v', d_ab)

        # if auroc_cxr_val > self.best_auroc_cxr_val:
        #     # save CXR encoder model
        #     self.save_checkpoint(prefix=f"best_CXR_encoder")
        #     with open(f'{self.args.save_dir}/best_cxr_model_epoch.txt', "a") as cxrfile: 
        #         cxrfile.write(f'Epoch {self.epoch} >> val AUROC : {auroc_cxr_val} \n')
        #     # save last CXR encoder best
        #     self.best_auroc_cxr_val = auroc_cxr_val


        # if auroc_ehr_val > self.best_auroc_ehr_val:
        #     # save EHR encoder model
        #     self.save_checkpoint(prefix=f"best_EHR_encoder")
        #     with open(f'{self.args.save_dir}/best_ehr_model_epoch.txt', "a") as ehrfile: 
        #         ehrfile.write(f'Epoch {self.epoch} >> val AUROC: {auroc_ehr_val} \n')
        #     # save last EHR encoder best
        #     self.best_auroc_ehr_val = auroc_ehr_val

        # # if self.epoch == 1:
        # #     prev_ua = u_a
        # #     prev_ub = u_b

        # # print('Prev u_a', prev_ua)
        # # print('Prev u_b', prev_ub)

        # self.epochs_stats['u_a'].append(u_a)
        # self.epochs_stats['u_b'].append(u_b)
        # self.epochs_stats['d_ab'].append(d_ab)

        # #print('Uncomment code below for our algorithm')
        # print('MILS parameters:')

        # threshold = 0.04
        # reduction = 0.5
        # fus_reduction = reduction
        # # max_reduction = 0.001
        # # waiting_time = 3
        # # soft_reduction = reduction * 2

        # with open(f'{self.args.save_dir}/params.txt', "w") as paramsfile:
        #     #params = f'Run params \n Threshold: {threshold} \n Reduction: {reduction} \n Max reduction: {max_reduction} \n Wait time: {waiting_time} \n Soft reduction: {soft_reduction}'
        #     params = f'Run params \n Threshold: {threshold} \n Reduction: {reduction} \n Fus_reduction: {fus_reduction}'

        #     paramsfile.write(params)

        # print('MILS: ORIGINAL ALGORITHM')

        # if u_a > 0 and u_b > 0:
        #     print('Case 1: u_a > 0 and u_b > 0')
        #     for g in self.optimizer.param_groups:
        #         print('All learning rates are default ones...checking...')
        #         g['lr'] = self.lr
        #         print(g['lr'])

        # if u_a == u_b:
        #     print('Case equal: d_ab == 0')
        #     for g in self.optimizer.param_groups:
        #         print('We do not modify anything, we keep things as they are...')
        #         g['lr'] = self.lr
        #         print(g['lr'])

        # if u_a > 0 and u_b < 0 and abs(d_ab) > threshold:
        #     print('Case 2: u_a > 0 and u_b < 0 and abs(d_ab) > threshold')
        #     self.optimizer.param_groups[1]['lr'] = self.lr * reduction
        #     self.optimizer.param_groups[2]['lr'] = self.lr * reduction
        #     # self.optimizer.param_groups[1]['lr'] = self.optimizer.param_groups[1]['lr'] * reduction
        #     # self.optimizer.param_groups[2]['lr'] = self.optimizer.param_groups[2]['lr'] * reduction
        #     print('Modified CXR encoder and projection learning rate to...', self.optimizer.param_groups[1]['lr'], self.optimizer.param_groups[2]['lr'])

        #     self.optimizer.param_groups[3]['lr'] = self.lr * fus_reduction
        #     self.optimizer.param_groups[4]['lr'] = self.lr * fus_reduction           
        #     self.optimizer.param_groups[5]['lr'] = self.lr * fus_reduction
        #     print('Changed also Fusion to...', self.optimizer.param_groups[3]['lr'], self.optimizer.param_groups[4]['lr'], self.optimizer.param_groups[5]['lr'])

        # if u_a < 0 and u_b > 0 and abs(d_ab) > threshold:
        #     print('Case 3: u_a < 0 and u_b > 0 and abs(d_ab) > threshold')
        #     self.optimizer.param_groups[0]['lr'] = self.lr * reduction
        #     #self.optimizer.param_groups[0]['lr'] = self.optimizer.param_groups[0]['lr'] * reduction
        #     print('Modified EHR encoder learning rate to...', self.optimizer.param_groups[0]['lr'])

        #     self.optimizer.param_groups[3]['lr'] = self.lr * fus_reduction
        #     self.optimizer.param_groups[4]['lr'] = self.lr * fus_reduction            
        #     self.optimizer.param_groups[5]['lr'] = self.lr * fus_reduction
        #     print('Changed also Fusion to...', self.optimizer.param_groups[3]['lr'], self.optimizer.param_groups[4]['lr'], self.optimizer.param_groups[5]['lr'])


        # if u_a < 0 and u_b < 0 and abs(d_ab) < threshold:
        #     print('Case 4: u_a < 0 and u_b < 0 and abs(d_ab) < threshold')
        #     for g in self.optimizer.param_groups:
        #         g['lr'] = self.lr
        #         print(g['lr'])
        #         # if self.optimizer.param_groups[0]['lr'] < self.lr:
        #         #     self.optimizer.param_groups[0]['lr'] = self.optimizer.param_groups[0]['lr'] / reduction
        #         # if self.optimizer.param_groups[1]['lr'] < self.lr:
        #         #     self.optimizer.param_groups[1]['lr'] = self.optimizer.param_groups[1]['lr'] / reduction
        #         #     self.optimizer.param_groups[2]['lr'] = self.optimizer.param_groups[2]['lr'] / reduction
        #         # if self.optimizer.param_groups[3]['lr'] < self.lr:
        #         #     self.optimizer.param_groups[3]['lr'] = self.optimizer.param_groups[3]['lr'] / reduction
        #         #     self.optimizer.param_groups[4]['lr'] = self.optimizer.param_groups[4]['lr'] / reduction
        #         #     self.optimizer.param_groups[5]['lr'] = self.optimizer.param_groups[5]['lr'] / reduction

        # if u_a < 0 and u_b < 0 and abs(d_ab) > threshold:
        #     if u_a < u_b:
        #         print('Case 5: u_a < 0 and u_b < 0 and abs(d_ab) > threshold and u_a < u_b')
        #         self.optimizer.param_groups[0]['lr'] = self.lr * reduction
        #         #self.optimizer.param_groups[0]['lr'] = self.optimizer.param_groups[0]['lr'] * reduction
        #         print('Modified EHR encoder learning rate to...', self.optimizer.param_groups[0]['lr'])

        #         self.optimizer.param_groups[3]['lr'] = self.lr * fus_reduction
        #         self.optimizer.param_groups[4]['lr'] = self.lr * fus_reduction            
        #         self.optimizer.param_groups[5]['lr'] = self.lr * fus_reduction
        #         print('Changed also Fusion to...', self.optimizer.param_groups[3]['lr'], self.optimizer.param_groups[4]['lr'], self.optimizer.param_groups[5]['lr'])

        #     else:
        #         print('Case 6: u_a < 0 and u_b < 0 and abs(d_ab) > threshold and u_a > u_b')
        #         self.optimizer.param_groups[1]['lr'] = self.lr * reduction
        #         self.optimizer.param_groups[2]['lr'] = self.lr * reduction
        #         # self.optimizer.param_groups[1]['lr'] = self.optimizer.param_groups[1]['lr'] * reduction
        #         # self.optimizer.param_groups[2]['lr'] = self.optimizer.param_groups[2]['lr'] * reduction
        #         print('Modified CXR encoder and projection learning rate to...', self.optimizer.param_groups[1]['lr'], self.optimizer.param_groups[2]['lr'])

        #         self.optimizer.param_groups[3]['lr'] = self.lr * fus_reduction
        #         self.optimizer.param_groups[4]['lr'] = self.lr * fus_reduction            
        #         self.optimizer.param_groups[5]['lr'] = self.lr * fus_reduction
        #         print('Changed also Fusion to...', self.optimizer.param_groups[3]['lr'], self.optimizer.param_groups[4]['lr'], self.optimizer.param_groups[5]['lr'])
       
        # # # New addition
        # # if self.optimizer.param_groups[1]['lr'] - self.optimizer.param_groups[0]['lr'] == 0:
        # #     self.optimizer.param_groups[3]['lr'] = self.optimizer.param_groups[1]['lr'] 
        # #     self.optimizer.param_groups[4]['lr'] = self.optimizer.param_groups[1]['lr']           
        # #     self.optimizer.param_groups[5]['lr'] = self.optimizer.param_groups[1]['lr']

        # # elif self.optimizer.param_groups[1]['lr'] - self.optimizer.param_groups[0]['lr'] > 0:
        # #     self.optimizer.param_groups[3]['lr'] = self.optimizer.param_groups[1]['lr'] 
        # #     self.optimizer.param_groups[4]['lr'] = self.optimizer.param_groups[1]['lr']            
        # #     self.optimizer.param_groups[5]['lr'] = self.optimizer.param_groups[1]['lr']
        
        # # elif self.optimizer.param_groups[1]['lr'] - self.optimizer.param_groups[0]['lr'] < 0:
        # #     self.optimizer.param_groups[3]['lr'] = self.optimizer.param_groups[0]['lr']
        # #     self.optimizer.param_groups[4]['lr'] = self.optimizer.param_groups[0]['lr']        
        # #     self.optimizer.param_groups[5]['lr'] = self.optimizer.param_groups[0]['lr']

        # # else:
        # #     print('This should not happen....')

        # print('Threshold', threshold)
        # print('Reduction', reduction)

        # #################################
        # ### END OF THE BLOCK

        ### Added for HT
        if self.epoch == 1:
            for g in self.optimizer.param_groups:
                g['lr'] = run_params.lrate
                print(f"Epoch {self.epoch} -> learning rate {g['lr']}")
        for g in self.optimizer.param_groups:
            learning_rate_training = g['lr']
            print(f"Epoch {self.epoch} -> learning rate {g['lr']}")
        ### Added for HT
        
        # Getting utilizations
        print('Scheduler on validation AUROC before training round...')
        with open(f'{self.args.save_dir}/epoch_stats.json', "r") as outfile:  # reading last validation measure
                    json_file = json.load(outfile)
                    auroc_cxr_val = json_file['auroc cxr val'][-1]
                    auroc_ehr_val = json_file['auroc ehr val'][-1]
                    auroc_val = json_file['auroc val'][-1]
                    # if self.epoch != 1:
                    #     previous_auroc_val = json_file['auroc val'][-2]

                    # if self.epoch != 1:
                    #     prev_ua = json_file['u_a'][-1]
                    #     prev_ub = json_file['u_b'][-1]
                    #     prev_d_ab = json_file['d_ab'][-1]

        print('last auroc_cxr_val', auroc_cxr_val)
        print('last auroc_ehr_val', auroc_ehr_val)
        print('last auroc_val', auroc_val)

        u_a = (auroc_val - auroc_ehr_val) / auroc_val
        u_b = (auroc_val - auroc_cxr_val) / auroc_val

        print('U_A v', u_a) 
        print('U_B v', u_b)
        d_ab = u_a - u_b
        print('Distance v', d_ab)  

        if auroc_cxr_val > self.best_auroc_cxr_val:
            # save CXR encoder model
            self.save_checkpoint(prefix=f"best_CXR_encoder")
            with open(f'{self.args.save_dir}/best_cxr_model_epoch.txt', "a") as cxrfile: 
                cxrfile.write(f'Epoch {self.epoch} >> val AUROC : {auroc_cxr_val} \n')
            # save last CXR encoder best
            self.best_auroc_cxr_val = auroc_cxr_val


        if auroc_ehr_val > self.best_auroc_ehr_val:
            # save EHR encoder model
            self.save_checkpoint(prefix=f"best_EHR_encoder")
            with open(f'{self.args.save_dir}/best_ehr_model_epoch.txt', "a") as ehrfile: 
                ehrfile.write(f'Epoch {self.epoch} >> val AUROC: {auroc_ehr_val} \n')
            # save last EHR encoder best
            self.best_auroc_ehr_val = auroc_ehr_val

        self.epochs_stats['u_a'].append(u_a)
        self.epochs_stats['u_b'].append(u_b)
        self.epochs_stats['d_ab'].append(d_ab) 
        self.epochs_stats['lr'].append(learning_rate_training) 

        #delta_weight = run_params.delta_weight  # original without emphasis on cxr
        delta_1_weight = run_params.delta_1_weight  
        delta_2_weight = run_params.delta_2_weight
        #print('In train', delta_weight)
        print('In train', delta_1_weight)
        print('In train', delta_2_weight)

        ## Training loop

        steps = len(self.train_dl)
        for i, (x, img, y_ehr, y_cxr, seq_lengths, pairs) in enumerate (self.train_dl):
            y = self.get_gt(y_ehr, y_cxr)
            x = torch.from_numpy(x).float()
            x = x.to(self.device)
            y = y.to(self.device)
            img = img.to(self.device)

            output = self.model(x, seq_lengths, img, pairs)
            
            pred = output[self.args.fusion_type]

            ############################## Modified part here
            ## Student CXR prediction
            preds_cxr , loss_student_cxr, feats_cxr, logits_student_cxr = self.model.cxr_model(x=img.to(self.device), labels=torch.from_numpy(y_ehr).float().to(self.device)) 

            ## Student EHR prediction
            preds_ehr, feats_ehr, logits_student_ehr = self.model.ehr_model(x=x.to(self.device), seq_lengths=seq_lengths)
            
            loss_EHR = torch.nn.BCELoss(size_average=True)
            loss_student_ehr = loss_EHR(preds_ehr.squeeze().to(self.device), torch.from_numpy(y_ehr).float().to(self.device))
            #loss_student_ehr = loss_EHR(preds_ehr.to(self.device), torch.from_numpy(y_ehr).float().to(self.device))

            cxrPRED = torch.cat((cxrPRED, preds_cxr), 0)
            ehrPRED = torch.cat((ehrPRED, preds_ehr), 0)

            ################################ end of modified part

            ############################### Added for distillation

            ############ Supervised losses  ##############
    
            #loss_fusion_student = self.loss(pred, y)   # student loss
            loss_fusion_student = self.loss(pred.squeeze(), y)   # student loss

            #supervised_losses = (1 - self.alpha) * loss_fusion_student + (1 - self.beta - self.gamma) * loss_student_cxr + (1 - self.delta - self.epsilon) * loss_student_ehr
            supervised_losses = loss_fusion_student + loss_student_cxr + loss_student_ehr

            #supervised_losses = loss_fusion_student + loss_student_cxr + loss_student_ehr

            #############################################
            ######## UNI MODAL ENSEMBLES #####

            #### Ensemble cxr loss
            with torch.no_grad():
                output_classes = 1 # number of classes of the classification head
                cxr_ensemble_result = torch.zeros([1, output_classes], dtype=torch.int32).to(self.device)
                for teacher in self.cxr_ensemble:
                    _ , _ , _ , logits = teacher(x=img.to(self.device), labels=torch.from_numpy(y_ehr).float().to(self.device))  # had to modify the cxr_models.py to get the logits (add one more element to return)
                    cxr_ensemble_result = torch.add(cxr_ensemble_result, logits)
                    #print('CXR ensemble', len(self.cxr_ensemble))
                cxr_ensemble_result = torch.div(cxr_ensemble_result, len(self.cxr_ensemble))
            
            # CXR KD loss
            sigmoid1 = nn.Sigmoid()
            p_cxr_student = sigmoid1(logits_student_cxr)
            
            sigmoid2 = nn.Sigmoid()
            #p_teacher = sigmoid2(output_teacher[self.args.fusion_type])
            p_cxr_teachers = sigmoid2(cxr_ensemble_result)

            # NOTE: Modified for binary case w.r.t. multilabel case
            loss_uni_cxr_kd = nn.BCELoss()(p_cxr_student.to(self.device), p_cxr_teachers.to(self.device)) 


            #### Ensemble ehr loss
            with torch.no_grad():
                output_classes = 1 # number of classes of the classification head
                ehr_ensemble_result = torch.zeros([1, output_classes], dtype=torch.int32).to(self.device)  
                for teacher in self.ehr_ensemble:
                    _ , _, logits = teacher(x=x.to(self.device), seq_lengths=seq_lengths) # had to modify the cxr_models.py to get the logits (add one more element to return)
                    ehr_ensemble_result = torch.add(ehr_ensemble_result, logits)
                    #print('EHR ensemble', len(self.ehr_ensemble))
                ehr_ensemble_result = torch.div(ehr_ensemble_result, len(self.ehr_ensemble))
            
            # CXR KD loss
            sigmoid1 = nn.Sigmoid()
            p_ehr_student = sigmoid1(logits_student_ehr)
            
            sigmoid2 = nn.Sigmoid()
            #p_teacher = sigmoid2(output_teacher[self.args.fusion_type])
            p_ehr_teachers = sigmoid2(ehr_ensemble_result)

            # NOTE: Modified for binary case w.r.t. multilabel case
            loss_uni_ehr_kd =  nn.BCELoss()(p_ehr_student.to(self.device), p_ehr_teachers.to(self.device))


            ##################################

            #uni_modal_kd_losses = self.gamma * loss_uni_cxr_kd + self.epsilon * loss_uni_ehr_kd
            
            # uni_modal_kd_losses = loss_uni_cxr_kd + loss_uni_ehr_kd  # original before cxr emphasis
            uni_modal_kd_losses = (delta_1_weight * loss_uni_cxr_kd) + (delta_2_weight * loss_uni_ehr_kd)


            #loss = supervised_losses + fusion_kd_losses + uni_modal_kd_losses
            #loss = supervised_losses + ( delta_weight * uni_modal_kd_losses )   # original before cxr emphasis
            loss = supervised_losses + uni_modal_kd_losses
            #loss = supervised_losses + fusion_kd_losses + modality_difference_loss

            epoch_cxr_loss += loss_student_cxr.item()
            epoch_fusion_loss += loss_fusion_student.item()
            epoch_ehr_loss += loss_student_ehr.item()
            # epoch_kd_fusion_ehr_loss += [loss_fusion_cxr_kd.item()]
            # epoch_kd_fusion_cxr_loss += loss_fusion_ehr_kd.item()
            # epoch_kd_fusion_loss += loss_fusion_kd.item()
            epoch_kd_uni_ehr_loss += loss_uni_ehr_kd.item()
            epoch_kd_uni_cxr_loss += loss_uni_cxr_kd.item()

            ##################################### End of added distillation

            epoch_loss += loss.item()
            if self.args.align > 0.0:
                loss = loss + self.args.align * output['align_loss']
                epoch_loss_align = epoch_loss_align + self.args.align * output['align_loss'].item()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            outPRED = torch.cat((outPRED, pred), 0)
            outGT = torch.cat((outGT, y), 0)

            if i % 100 == 9:
                eta = self.get_eta(self.epoch, i)
                print(f" epoch [{self.epoch:04d} / {self.args.epochs:04d}] [{i:04}/{steps}] eta: {eta:<20}  lr: \t{self.optimizer.param_groups[0]['lr']:0.4E} loss: \t{epoch_loss/i:0.5f} loss align {epoch_loss_align/i:0.4f}")
        ret = self.computeAUROC(outGT.data.cpu().numpy(), outPRED.data.cpu().numpy(), 'train')
        #################### Modified part here
        ret_cxr = self.computeAUROC(outGT.data.cpu().numpy(), cxrPRED.data.cpu().numpy(), 'train')
        ret_ehr = self.computeAUROC(outGT.data.cpu().numpy(), ehrPRED.data.cpu().numpy(), 'train')
        #################### End of modified part here
        self.epochs_stats['loss train'].append(epoch_loss/i)  # total loss 
        self.epochs_stats['loss align train'].append(epoch_loss_align/i) 
        #################### Modified part here
        #self.epochs_stats['loss fusion train'].append(epoch_fusion_loss/i)
        self.epochs_stats['loss cxr train'].append(epoch_cxr_loss/i)  # supervised signal
        self.epochs_stats['loss ehr train'].append(epoch_ehr_loss/i)  # supervised signal
        self.epochs_stats['loss fusion train'].append(epoch_fusion_loss/i)  # supervised signal
        self.epochs_stats['loss fusion cxr kd train'].append(epoch_kd_fusion_cxr_loss/i) #multimodal loss
        self.epochs_stats['loss fusion ehr kd train'].append(epoch_kd_fusion_ehr_loss/i)  #multimodal loss 
        self.epochs_stats['loss fusion kd train'].append(epoch_kd_fusion_loss/i)  # multimodal loss

        self.epochs_stats['loss uni ehr kd train'].append(epoch_kd_uni_ehr_loss/i)  # uni-modal signal
        self.epochs_stats['loss uni cxr kd train'].append(epoch_kd_uni_cxr_loss/i)  # uni-modal signal

        self.epochs_stats['auroc cxr train'].append(ret_cxr['auroc_mean'])
        self.epochs_stats['auroc ehr train'].append(ret_ehr['auroc_mean'])
        self.epochs_stats['auroc train'].append(ret['auroc_mean'])

        #self.epochs_stats['loss difference train'].append(epoch_modality_difference_loss/i)

        #print('Modality difference loss:', epoch_modality_difference_loss/i)

        # LR logging
        self.epochs_stats['lr ehr'].append(self.optimizer.param_groups[0]['lr'])

        assert self.optimizer.param_groups[1]['lr'] == self.optimizer.param_groups[2]['lr']
        self.epochs_stats['lr cxr'].append(self.optimizer.param_groups[1]['lr'])

        assert self.optimizer.param_groups[3]['lr'] == self.optimizer.param_groups[4]['lr']
        assert self.optimizer.param_groups[3]['lr'] == self.optimizer.param_groups[5]['lr']
        self.epochs_stats['lr fusion'].append(self.optimizer.param_groups[3]['lr'])
        print('Checking after training round...')
        print('Checking...LR EHR', self.optimizer.param_groups[0]['lr'])
        print('Checking...LR CXR', self.optimizer.param_groups[1]['lr'])
        print('Checking...LR FUS', self.optimizer.param_groups[4]['lr'])
        
        with open(f'{self.args.save_dir}/epoch_stats.json', "w") as outfile:  # saving results for reproducibility of the graphs
            json.dump(self.epochs_stats, outfile)
        #################### End of modified part

        wandb.log({"val_fus_loss": self.epochs_stats['loss val'][-1],
             "train_fus_loss": self.epochs_stats['loss train'][-1],
             "val_fus_auroc": self.epochs_stats['auroc val'][-1],
             "train_fus_auroc": self.epochs_stats['auroc train'][-1],
             
             "val_cxr_loss": self.epochs_stats['loss cxr val'][-1],
             "train_cxr_loss": self.epochs_stats['loss cxr train'][-1],
             "val_cxr_auroc": self.epochs_stats['auroc cxr val'][-1],
             "train_cxr_auroc": self.epochs_stats['auroc cxr train'][-1],

             "val_ehr_loss": self.epochs_stats['loss ehr val'][-1],
             "train_ehr_loss": self.epochs_stats['loss ehr train'][-1],
             "val_ehr_auroc": self.epochs_stats['auroc ehr val'][-1],
             "train_ehr_auroc": self.epochs_stats['auroc ehr train'][-1],

            "u_a": self.epochs_stats['u_a'][-1],
             "u_b": self.epochs_stats['u_b'][-1],
             "d_ab": self.epochs_stats['d_ab'][-1],

        })

        return ret
    
    
    def validate(self, dl):
        print(f'starting val epoch {self.epoch}')
        epoch_loss = 0
        epoch_loss_align = 0
        ####################### Modified part
        epoch_cxr_loss = 0
        epoch_ehr_loss = 0
        #epoch_fusion_loss = 0
        ####################### End of modified part
        # ehr_features = torch.FloatTensor()
        # cxr_features = torch.FloatTensor()
        outGT = torch.FloatTensor().to(self.device)
        #outGT = torch.FloatTensor().to(self.device)
        outPRED = torch.FloatTensor().to(self.device)
        outPRED_teacher1 = torch.FloatTensor().to(self.device)
        outPRED_teacher2 = torch.FloatTensor().to(self.device)
        outPRED_teacher3 = torch.FloatTensor().to(self.device)
        outPRED_teacher1_cxr = torch.FloatTensor().to(self.device)
        outPRED_teacher2_cxr = torch.FloatTensor().to(self.device)
        outPRED_teacher3_cxr = torch.FloatTensor().to(self.device)
        outPRED_teacher1_ehr = torch.FloatTensor().to(self.device)
        outPRED_teacher2_ehr = torch.FloatTensor().to(self.device)
        outPRED_teacher3_ehr = torch.FloatTensor().to(self.device)
        outPRED_cxr1 = torch.FloatTensor().to(self.device)
        outPRED_cxr2 = torch.FloatTensor().to(self.device)
        outPRED_cxr3 = torch.FloatTensor().to(self.device)
        outPRED_ehr1 = torch.FloatTensor().to(self.device)
        outPRED_ehr2 = torch.FloatTensor().to(self.device)
        outPRED_ehr3 = torch.FloatTensor().to(self.device)
        ################################# Modified part here
        cxrPRED = torch.FloatTensor().to(self.device)
        ehrPRED = torch.FloatTensor().to(self.device)
        ################################# End of modified part here

        with torch.no_grad():
            for i, (x, img, y_ehr, y_cxr, seq_lengths, pairs) in enumerate (dl):
                y = self.get_gt(y_ehr, y_cxr)

                x = torch.from_numpy(x).float()
                x = Variable(x.to(self.device), requires_grad=False)
                y = Variable(y.to(self.device), requires_grad=False).squeeze()
                img = img.to(self.device)
                output = self.model(x, seq_lengths, img, pairs)
                
                #pred = output[self.args.fusion_type]
                pred = output[self.args.fusion_type].squeeze()
                
                if self.args.fusion_type != 'uni_cxr':
                    if len(pred.shape) > 1:
                         pred = pred.squeeze()
                           
                ##################### Modified part here 
                loss_fusion = self.loss(pred, y)
                
                preds_cxr , loss_cxr, feats_cxr, logits_cxr  = self.model.cxr_model(x=img.to(self.device), labels=torch.from_numpy(y_ehr).float().to(self.device))  # using EHR labels for 25 class model!
                #if i == 0:
                #    print('Checking CXR model has output 25 classes ==> ', self.cxr_model.classifier, preds_cxr.size())
                    
                preds_ehr, feats_ehr, logits_ehr = self.model.ehr_model(x=x.to(self.device), seq_lengths=seq_lengths)
                loss_EHR = torch.nn.BCELoss(size_average=True)

                loss_ehr = loss_EHR(preds_ehr.squeeze().to(self.device), torch.from_numpy(y_ehr).float().to(self.device))
                #loss_ehr = loss_EHR(preds_ehr.to(self.device), torch.from_numpy(y_ehr).float().to(self.device))

                #loss_scaling = (1, 1, 1)  # weight for each loss component (scaling) 

                loss = loss_fusion

                #print(f'Total loss {loss}\nLoss fusion {loss_fusion}\nLoss CXR {loss_cxr} and {loss_cxr2}\nLoss EHR {loss_ehr}') 

                cxrPRED = torch.cat((cxrPRED, preds_cxr), 0)
                ehrPRED = torch.cat((ehrPRED, preds_ehr), 0)

                #epoch_fusion_loss += loss_fusion.item()
                epoch_cxr_loss += loss_cxr.item()
                epoch_ehr_loss += loss_ehr.item()
                ##################### End of modified part
                epoch_loss += loss.item()
                if self.args.align > 0.0:

                    epoch_loss_align +=  output['align_loss'].item()
                outPRED = torch.cat((outPRED, pred), 0)
                outGT = torch.cat((outGT, y), 0)
                # if 'ehr_feats' in output:
                #     ehr_features = torch.cat((ehr_features, output['ehr_feats'].data.cpu()), 0)
                # if 'cxr_feats' in output:
                #     cxr_features = torch.cat((cxr_features, output['cxr_feats'].data.cpu()), 0)

                #### Added for checking ensemble performances
                # if self.epoch == 1:
                        
                #     # Teacher fusion output

                #     teacher1_output = self.teacher_model1(x, seq_lengths, img, pairs)
                #     teacher_pred1 = teacher1_output[self.args.fusion_type]
                #     outPRED_teacher1 = torch.cat((outPRED_teacher1, teacher_pred1), 0)

                #     teacher2_output = self.teacher_model2(x, seq_lengths, img, pairs)
                #     teacher_pred2 = teacher2_output[self.args.fusion_type]
                #     outPRED_teacher2 = torch.cat((outPRED_teacher2, teacher_pred2), 0)

                #     teacher3_output = self.teacher_model3(x, seq_lengths, img, pairs)
                #     teacher_pred3 = teacher3_output[self.args.fusion_type]
                #     outPRED_teacher3 = torch.cat((outPRED_teacher3, teacher_pred3), 0)

                #     # Teacher fusion CXR output

                #     preds_cxr1 , _ , _, _ = self.teacher_model1.cxr_model(x=img.to(self.device), labels=y_cxr.to(self.device)) 
                #     outPRED_teacher1_cxr = torch.cat((outPRED_teacher1_cxr, preds_cxr1), 0)
                    
                #     preds_cxr2 , _ , _, _ = self.teacher_model2.cxr_model(x=img.to(self.device), labels=y_cxr.to(self.device)) 
                #     outPRED_teacher2_cxr = torch.cat((outPRED_teacher2_cxr, preds_cxr2), 0)

                #     preds_cxr3 , _ , _, _ = self.teacher_model3.cxr_model(x=img.to(self.device), labels=y_cxr.to(self.device)) 
                #     outPRED_teacher3_cxr = torch.cat((outPRED_teacher3_cxr, preds_cxr3), 0)

                #     # Teacher fusion EHR output
                    
                #     preds_ehr1, _ , _= self.teacher_model1.ehr_model(x=x.to(self.device), seq_lengths=seq_lengths)
                #     outPRED_teacher1_ehr = torch.cat((outPRED_teacher1_ehr , preds_ehr1), 0)

                #     preds_ehr2, _ , _ = self.teacher_model2.ehr_model(x=x.to(self.device), seq_lengths=seq_lengths)
                #     outPRED_teacher2_ehr = torch.cat((outPRED_teacher2_ehr , preds_ehr2), 0)

                #     preds_ehr3, _ , _ = self.teacher_model3.ehr_model(x=x.to(self.device), seq_lengths=seq_lengths)
                #     outPRED_teacher3_ehr = torch.cat((outPRED_teacher3_ehr , preds_ehr3), 0)

                #     # CXR ensemble models output

                #     preds_cxr1 , _ , _, _ = self.cxr_model1(x=img.to(self.device), labels=y_cxr.to(self.device)) 
                #     outPRED_cxr1 = torch.cat((outPRED_cxr1, preds_cxr1), 0)
                    
                #     preds_cxr2 , _ , _, _ = self.cxr_model2(x=img.to(self.device), labels=y_cxr.to(self.device)) 
                #     outPRED_cxr2 = torch.cat((outPRED_cxr2, preds_cxr2), 0)

                #     preds_cxr3 , _ , _, _ = self.cxr_model3(x=img.to(self.device), labels=y_cxr.to(self.device)) 
                #     outPRED_cxr3 = torch.cat((outPRED_cxr3, preds_cxr3), 0)

                #     # EHR ensemble models output

                #     preds_ehr1, _ , _= self.ehr_model1(x=x.to(self.device), seq_lengths=seq_lengths)
                #     outPRED_ehr1 = torch.cat((outPRED_ehr1, preds_ehr1), 0)

                #     preds_ehr2, _ , _ = self.ehr_model2(x=x.to(self.device), seq_lengths=seq_lengths)
                #     outPRED_ehr2 = torch.cat((outPRED_ehr2, preds_ehr2), 0)

                #     preds_ehr3, _ , _ = self.ehr_model3(x=x.to(self.device), seq_lengths=seq_lengths)
                #     outPRED_ehr3 = torch.cat((outPRED_ehr3, preds_ehr3), 0)
                #### End of added checking ensemble performance
        
        # self.scheduler.step(epoch_loss/len(self.val_dl))

        print(f"val [{self.epoch:04d} / {self.args.epochs:04d}] validation loss: \t{epoch_loss/i:0.5f} \t{epoch_loss_align/i:0.5f}")
        ret = self.computeAUROC(outGT.data.cpu().numpy(), outPRED.data.cpu().numpy(), 'validation')
        np.save(f'{self.args.save_dir}/pred.npy', outPRED.data.cpu().numpy()) 
        np.save(f'{self.args.save_dir}/gt.npy', outGT.data.cpu().numpy()) 
        #################### Modified part here
        # if self.epoch == 1:
        #     print('----- ENSEMBLE - MODELS PERFORMANCE -----')
        #     print('Fusion teacher 1 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_teacher1.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('Fusion teacher 2 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_teacher2.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('Fusion teacher 3 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_teacher3.data.cpu().numpy(), 'validation')['auroc_mean'])

        #     print('CXR teacher 1 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_teacher1_cxr.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('CXR teacher 2 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_teacher2_cxr.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('CXR teacher 3 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_teacher3_cxr.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('EHR teacher 1 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_teacher1_ehr.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('EHR teacher 2 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_teacher2_ehr.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('EHR teacher 3 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_teacher3_ehr.data.cpu().numpy(), 'validation')['auroc_mean'])

        #     print('CXR 1 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_cxr1.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('CXR 2 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_cxr2.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('CXR 3 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_cxr3.data.cpu().numpy(), 'validation')['auroc_mean'])

        #     print('EHR 1 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_ehr1.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('EHR 2 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_ehr2.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('EHR 3 AUROC', self.computeAUROC(outGT.data.cpu().numpy(), outPRED_ehr3.data.cpu().numpy(), 'validation')['auroc_mean'])
        #     print('--------------------')
        ret_cxr = self.computeAUROC(outGT.data.cpu().numpy(), cxrPRED.data.cpu().numpy(), 'validation')
        ret_ehr = self.computeAUROC(outGT.data.cpu().numpy(), ehrPRED.data.cpu().numpy(), 'validation')
        #np.save(f'{self.args.save_dir}/cxrpred.npy', cxrPRED.data.cpu().numpy()) 
        #np.save(f'{self.args.save_dir}/ehrpred.npy', ehrPRED.data.cpu().numpy()) 
        #################### End of modified part here
        # Printed for testing
        print('Evaluation...')
        print('Dataset size', outGT.shape)
        print('CXR unimodal AUROC', ret_cxr['auroc_mean'], 'CXR unimodal AUPRC', ret_cxr['auprc_mean'])
        print('EHR unimodal AUROC', ret_ehr['auroc_mean'], 'EHR unimodal AUPRC', ret_ehr['auprc_mean'])
        self.print_and_write(ret_cxr, isbest=True, prefix='cxr test', filename='results_val_cxr.txt')
        self.print_and_write(ret_ehr, isbest=True, prefix='ehr test', filename='results_val_ehr.txt')

        # if 'ehr_feats' in output:
        #     np.save(f'{self.args.save_dir}/ehr_features.npy', ehr_features.data.cpu().numpy())
        # if 'cxr_feats' in output:
        #     np.save(f'{self.args.save_dir}/cxr_features.npy', cxr_features.data.cpu().numpy())
        self.epochs_stats['auroc val'].append(ret['auroc_mean'])

        self.epochs_stats['loss val'].append(epoch_loss/i)
        self.epochs_stats['loss align val'].append(epoch_loss_align/i)
        # print(f'true {outGT.data.cpu().numpy().sum()}/{outGT.data.cpu().numpy().shape}')
        # print(f'true {outGT.data.cpu().numpy().sum()/outGT.data.cpu().numpy().shape[0]} ({outGT.data.cpu().numpy().sum()}/{outGT.data.cpu().numpy().shape[0]})')

        ####################### Modified part
        #self.epochs_stats['loss fusion val'].append(epoch_fusion_loss/i)
        self.epochs_stats['loss cxr val'].append(epoch_cxr_loss/i)
        self.epochs_stats['loss ehr val'].append(epoch_ehr_loss/i)
        self.epochs_stats['auroc cxr val'].append(ret_cxr['auroc_mean'])
        self.epochs_stats['auroc ehr val'].append(ret_ehr['auroc_mean'])

        with open(f'{self.args.save_dir}/epoch_stats.json', "w") as outfile:  # saving results for reproducibility of the graphs
            json.dump(self.epochs_stats, outfile)
        ####################### End of modified part

        return ret

    def compute_late_fusion(self, y_true, uniout_cxr, uniout_ehr):
        y_true = np.array(y_true)
        predictions_cxr = np.array(uniout_cxr)
        predictions_ehr = np.array(uniout_ehr)
        best_weights = np.ones(y_true.shape[-1])
        best_auroc = 0.0
        weights = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        for class_idx in range(y_true.shape[-1]):
            for weight in weights:
                predictions = (predictions_ehr * best_weights) + (predictions_cxr * (1-best_weights))
                predictions[:, class_idx] = (predictions_ehr[:, class_idx] * weight) + (predictions_cxr[:, class_idx] * 1-weight)
                auc_scores = metrics.roc_auc_score(y_true, predictions, average=None)
                auroc_mean = np.mean(np.array(auc_scores))
                if auroc_mean > best_auroc:
                    best_auroc = auroc_mean
                    best_weights[class_idx] = weight
                # predictions = weight * predictions_cxr[]


        predictions = (predictions_ehr * best_weights) + (predictions_cxr * (1-best_weights))
        print(best_weights)

        auc_scores = metrics.roc_auc_score(y_true, predictions, average=None)
        ave_auc_micro = metrics.roc_auc_score(y_true, predictions,
                                            average="micro")
        ave_auc_macro = metrics.roc_auc_score(y_true, predictions,
                                            average="macro")
        ave_auc_weighted = metrics.roc_auc_score(y_true, predictions,
                                                average="weighted")
        
        # print(np.mean(np.array(auc_scores)

        # print()
        best_stats = {"auc_scores": auc_scores,
                "ave_auc_micro": ave_auc_micro,
                "ave_auc_macro": ave_auc_macro,
                "ave_auc_weighted": ave_auc_weighted,
                "auroc_mean": np.mean(np.array(auc_scores))
                }
        self.print_and_write(best_stats , isbest=True, prefix='late fusion weighted average')

        return best_stats 
    def eval_age(self):

        print('validating ... ')
           
        patiens = pd.read_csv('data/physionet.org/files/mimic-iv-1.0/core/patients.csv')
        subject_ids = np.array([int(item.split('_')[0]) for item in self.test_dl.dataset.ehr_files_paired])

        selected = patiens[patiens.subject_id.isin(subject_ids)]
        start = 18
        copy_ehr = np.copy(self.test_dl.dataset.ehr_files_paired)
        copy_cxr = np.copy(self.test_dl.dataset.cxr_files_paired)
        self.model.eval()
        step = 20
        for i in range(20, 100, step):
            subjects = selected.loc[((selected.anchor_age >= start) & (selected.anchor_age < i + step))].subject_id.values
            indexes = [jj for (jj, subject) in enumerate(subject_ids) if  subject in subjects]
            
            
            self.test_dl.dataset.ehr_files_paired = copy_ehr[indexes]
            self.test_dl.dataset.cxr_files_paired = copy_cxr[indexes]

            print(len(indexes))
            ret = self.validate(self.test_dl)
            print(f"{start}-{i + step} & {len(indexes)} & & & {ret['auroc_mean']:0.3f} & {ret['auprc_mean']:0.3f}")

            self.print_and_write(ret , isbest=True, prefix=f'{self.args.fusion_type} val', filename=f'results_test_{start}_{i + step}.txt')

            # print(f"{start}-{i + step} & {len(indexes)} & & & {ret['auroc_mean']:0.3f} & {ret['auprc_mean']:0.3f}")
            # print(f"{start}-{i + 10} & {len(indexes)} & & & {ret['auroc_mean']:0.3f} & {ret['auprc_mean']:0.3f}")
            # self.print_and_write(ret , isbest=True, prefix=f'{self.args.fusion_type} age_{start}_{i + 10}_{len(indexes)}', filename='results_test.txt')
            start = i + step
    def test(self):
        print('validating ... ')
        self.epoch = 0
        self.model.eval()
        ret = self.validate(self.val_dl)
        self.print_and_write(ret , isbest=True, prefix=f'{self.args.fusion_type} val', filename='results_val.txt')
        self.model.eval()
        ret = self.validate(self.test_dl)
        self.print_and_write(ret , isbest=True, prefix=f'{self.args.fusion_type} test', filename='results_test.txt')
        return

    def eval(self):
        # self.eval_age()
        print('validating ... ')
        self.epoch = 0
        self.model.eval()
        # ret = self.validate(self.val_dl)
        # self.print_and_write(ret , isbest=True, prefix=f'{self.args.fusion_type} val', filename='results_val.txt')
        # self.model.eval()
        ret = self.validate(self.test_dl)
        self.print_and_write(ret , isbest=True, prefix=f'{self.args.fusion_type} test', filename='results_test.txt')
        return
    
    def train(self):
        print('Executing init')
        wandb.init(project='MILS-MEDFUSE-C1-C2-1-EMPHASIS', name=f'{self.args.save_dir}'.split('/')[-1])
        print(wandb.config)
        print(f'running for fusion_type {self.args.fusion_type}')
        for self.epoch in range(self.start_epoch, self.args.epochs):
            self.model.eval()
            ret = self.validate(self.val_dl)
            self.save_checkpoint(prefix='last')

            if self.best_auroc < ret['auroc_mean']:
                self.best_auroc = ret['auroc_mean']
                self.best_stats = ret
                self.save_checkpoint()
                # print(f'saving best AUROC {ret["ave_auc_micro"]:0.4f} checkpoint')
                self.print_and_write(ret, isbest=True)
                self.patience = 0
            else:
                self.print_and_write(ret, isbest=False)
                self.patience+=1

            self.model.train()
            #self.train_epoch()
            self.train_epoch(run_params=wandb.config)
            self.plot_stats(key='loss', filename='loss.pdf')
            self.plot_stats(key='auroc', filename='auroc.pdf')
            if self.patience >= self.args.patience:
                break
        self.print_and_write(self.best_stats , isbest=True)

        
    

