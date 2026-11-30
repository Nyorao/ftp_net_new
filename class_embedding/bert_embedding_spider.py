import torch
from transformers import AutoModel, AutoTokenizer


# BONE_NAME = ['Background', 'L5', 'L4', 'L3', 'L2', 'L1', 'T12', 'T11', 'T10', 'T9', 'spinal canal', 'L5/S',
#              'L4/L5', 'L3/L4', 'L2/L3', 'L1/L2', 'T12/L1', 'T11/T12', 'T10/T11', 'T9/T10']
BONE_NAME2 = ['background', 'vertebra L5', 'vertebra L4', 'vertebra L3', 'vertebra L2', 'vertebra L1',
              'vertebra T12', 'vertebra T11', 'vertebra T10', 'vertebra T9', 'spinal canal',
              'intervertebral disc L5/S', 'intervertebral disc L4/L5', 'intervertebral disc L3/L4',
              'intervertebral disc L2/L3', 'intervertebral disc L1/L2', 'intervertebral disc T12/L1',
              'intervertebral disc T11/T12', 'intervertebral disc T10/T11', 'intervertebral disc T9/T10']

# Load the model
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# Load the model and tokenizer
url = "./pretrained_model/BiomedVLP-CXR-BERT-general"
tokenizer = AutoTokenizer.from_pretrained(url, trust_remote_code=True)
model = AutoModel.from_pretrained(url, output_hidden_states=True, trust_remote_code=True)
tokenizer_output = tokenizer.batch_encode_plus(batch_text_or_text_pairs=[f'A pixel of {item}.' for item in BONE_NAME2],
                                               add_special_tokens=True,
                                               padding='longest',
                                               return_attention_mask=True,
                                               return_tensors='pt')

# Calculate text embedding features
with torch.no_grad():
    embeddings = model(input_ids=tokenizer_output.input_ids,
                       attention_mask=tokenizer_output.attention_mask,
                       output_hidden_states=True,
                       return_dict=True)
    text_features = embeddings['pooler_output'].float()
    print(text_features.shape, text_features.dtype)
    torch.save(text_features, './class_embedding/spider_txt_encoding_BiomedVLP-CXR-BERT-general.pth')

# spider_txt_encoding_BiomedVLP-CXR-BERT-general   A pixel of vertebra L5
# spider_txt_encoding_BiomedVLP-CXR-BERT-general_1   A pixel of L5
# spider_txt_encoding_BiomedVLP-CXR-BERT-general_2   There is vertebra L5 in this magnetic resonance image.
