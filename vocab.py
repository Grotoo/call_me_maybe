from llm_sdk import Small_LLM_Model

model.get_path_to_vocab_file()



import json

from llm_sdk import Small_LLM_Model

model = Small_LLM_Model()

path = model.get_path_to_vocab_file()
print("path:", path)

with open(path, "r", encoding="utf-8") as f:
    vocab = json.load(f)

print("type:", type(vocab))
print("length:", len(vocab))

# first 10 entries
for i, item in enumerate(vocab.items()):
    if i >= 10:
        break
    print(item)

# look up the IDs we already know (3838, 220, 17, 18)
known = {3838, 220, 17, 18}
for token, token_id in vocab.items():
    if token_id in known:
        print(token_id, repr(token))


id_to_token: dict[int, str] = {
    token_id: token.replace("Ġ", " ").replace("Ċ", "\n")
    for token, token_id in vocab.items()
}

print(repr(id_to_token[220]))    # should be ' '
print(repr(id_to_token[3838]))   # 'What'
print(repr(id_to_token[3555]))   # the ' What' token the model picked
print(len(id_to_token))