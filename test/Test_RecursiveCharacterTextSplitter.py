from langchain_text_splitters import RecursiveCharacterTextSplitter

text = "对于本设。备所有。遵守本指南中规定。的说明操作而导致的损害\nBrother。不承担任。何责任。"

spliter = RecursiveCharacterTextSplitter(
    separators=["\n","。"],
    chunk_size=10,
    chunk_overlap=5
)
res = spliter.split_text(text)
print(res)