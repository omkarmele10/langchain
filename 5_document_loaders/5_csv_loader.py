from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path='basic-data.csv')

docs = loader.load()

print(f" no. of row = no. of document  = {len(docs)}")
print(docs[1])