"""
data_loader/findings.py
Created on October 21, 2026

@author: Soroosh Tayebi Arasteh
https://github.com/tayebiarasteh
"""

CXR_E1 = ('cardiomegaly', 'pleural_effusion', 'consolidation', 'atelectasis', 'pneumothorax', 'nodule_mass', 'lung_opacity', 'pleural_thickening', 'infiltration', 'pulmonary_fibrosis')
CXR_HEADS_ONLY = ('aortic_enlargement', 'calcification', 'ild', 'other_lesion', 'rib_fracture', 'mediastinal_shift')
VINDR_CLASSES = {'cardiomegaly': 'Cardiomegaly', 'pleural_effusion': 'Pleural effusion', 'consolidation': 'Consolidation', 'atelectasis': 'Atelectasis', 'pneumothorax': 'Pneumothorax', 'nodule_mass': 'Nodule/Mass', 'lung_opacity': 'Lung Opacity', 'pleural_thickening': 'Pleural thickening', 'infiltration': 'Infiltration', 'pulmonary_fibrosis': 'Pulmonary fibrosis', 'aortic_enlargement': 'Aortic enlargement', 'calcification': 'Calcification', 'ild': 'ILD', 'other_lesion': 'Other lesion', 'rib_fracture': 'Rib fracture', 'mediastinal_shift': 'Mediastinal shift'}
VINDR_NO_FINDING = 'No finding'
NIH_4FINDINGS = ('airspace_opacity', 'pneumothorax', 'nodule_mass', 'fracture')
NIH_810 = ('cardiomegaly', 'pleural_effusion', 'consolidation', 'atelectasis', 'pneumothorax', 'nodule_mass', 'pleural_thickening', 'infiltration', 'pulmonary_fibrosis')
CQ500_ALL = ('ich', 'iph', 'ivh', 'sdh', 'edh', 'sah', 'chronic_bleed', 'fracture', 'calvarial_fracture', 'other_fracture', 'mass_effect', 'midline_shift')
CT_E2A = ('ich', 'iph', 'ivh', 'sdh', 'sah', 'mass_effect', 'midline_shift')
CT_HUMAN_ONLY = ('mass_effect', 'midline_shift')
NODULE = 'nodule'
GLEASON_4_5 = 'gleason_4_5'
MALIGNANT = 'malignant'
REFERABLE_DR = 'referable_dr'
