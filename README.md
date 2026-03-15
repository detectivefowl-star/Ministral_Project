\# Ministral\_Project



This is a local campaign intelligence project.



Main goals:

\- Generate campaign pitch packs with different hooks and rebuttals

\- Summarize research documents from DOCX and PDF files

\- Analyze CSV performance data

\- Compare bots, accents, and script variants using metadata maps



Current important files:

\- scripts\\main\_campaign\_engine.py

\- scripts\\stats\_review\_engine.py

\- scripts\\bot\_comparison\_engine.py

\- scripts\\ingest\\ingest\_csv\_excel.py

\- scripts\\ingest\\ingest\_docx.py

\- scripts\\ingest\\ingest\_pdf.py

\- scripts\\process\\chunk\_documents.py

\- scripts\\process\\chunk\_hook\_library.py

\- scripts\\process\\chunk\_metadata\_map.py

\- scripts\\process\\combine\_all\_chunks.py

\- scripts\\retrieve\\build\_embeddings.py

\- scripts\\retrieve\\search\_chunks.py



Data layout:

\- data\\raw = source files

\- data\\processed = processed JSON and chunk files

\- outputs = saved outputs and reports



What is already working:

\- ingestion for CSV/DOCX/PDF

\- chunking

\- embeddings

\- retrieval tests

\- hook library retrieval

\- qualifier library retrieval

\- bot/accent/script comparison using metadata map



Main next goals:

\- stabilize pitch pack format

\- improve campaign-specific qualifiers

\- improve rebuttal generation quality

\- expand CSV analytics for transfer rate and disposition performance

\- make comparison engines stronger



