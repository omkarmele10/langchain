from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('Py_prep.pdf')

docs = loader.load()

print(len(docs))
print(docs)

print(docs[0].page_content)
print(docs[1].metadata)

