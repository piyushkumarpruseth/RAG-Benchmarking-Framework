Does Semantic Chunking Improve RAG Retrieval Compared with Fixed-Size Chunking?
A Comparative Experimental Study of Document Chunking Strategies in Retrieval-Augmented Generation
•	Author: Piyush Kumar Pruseth
Affiliation: Department of Computer Science and Engineering, International Institute of Information Technology, Bhubaneswar, India.
________________________________________
Abstract
•	Retrieval-Augmented Generation (RAG) has emerged as an important approach for improving the reliability of Large Language Models (LLMs) by incorporating information retrieved from external knowledge sources. The effectiveness of a RAG system depends significantly on its retrieval component, where document chunking plays an important role in determining how information is segmented, embedded, and retrieved.
•	This research investigates whether semantic chunking provides measurable improvements in retrieval performance compared with conventional fixed-size chunking. Four document chunking strategies are considered: fixed-size chunking, recursive chunking, sentence-based chunking, and semantic chunking. A common embedding-based retrieval pipeline is implemented to evaluate these approaches using Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and Normalized Discounted Cumulative Gain (nDCG).
•	Preliminary experimental results show that fixed-size chunking achieves the highest scores across all four evaluation metrics, while semantic chunking obtains comparatively lower scores under the current experimental configuration. These observations suggest that more sophisticated chunking methods do not necessarily result in improved retrieval performance.
•	The current experiment uses a synthetically generated dataset and automatically assigned relevance labels. Consequently, the results are preliminary and should not be interpreted as conclusive evidence of the superiority of any particular chunking strategy. Further evaluation using real-world documents and independently validated relevance judgments is required.
•	Keywords: Retrieval-Augmented Generation, Semantic Chunking, Fixed-Size Chunking, Document Retrieval, Text Embeddings, Information Retrieval, Large Language Models.
________________________________________
1. Introduction
1.1 Background
•	Large Language Models have demonstrated significant capabilities in natural language understanding, text generation, and question answering. Despite these capabilities, language models may generate inaccurate responses or lack access to information that was not included in their training data.
•	Retrieval-Augmented Generation addresses these limitations by combining language generation with an external information retrieval mechanism.
•	Instead of relying exclusively on information encoded within model parameters, a RAG system retrieves relevant information from an external document collection and provides it as contextual input to a language model.

•	A typical RAG pipeline consists of the following stages:
1.	Document collection and preprocessing.
2.	Document chunking.
3.	Embedding generation.
4.	Vector representation and storage.
5.	Query embedding.
6.	Similarity-based retrieval.
7.	Context construction.
8.	Response generation.
•	Among these stages, document chunking is particularly important because it determines the size and boundaries of the text segments used during retrieval.
1.2 Problem Statement
•	A document may contain multiple paragraphs, sentences, and interconnected ideas. Dividing such a document into smaller segments can affect the amount of contextual information available during retrieval.
•	Fixed-size chunking divides text according to predefined size constraints. Although this method is straightforward and computationally efficient, it may separate information that is semantically connected.
•	Semantic chunking attempts to address this issue by considering semantic relationships between text segments when determining chunk boundaries.
•	However, semantic chunking may introduce additional computational requirements, and its effectiveness depends on the document collection, embedding model, similarity threshold, and retrieval configuration.
•	Therefore, the assumption that semantic chunking always improves retrieval performance requires experimental investigation.
1.3 Research Question
•	The primary research question investigated in this study is:
•	Does semantic chunking improve retrieval performance compared with fixed-size chunking in a Retrieval-Augmented Generation pipeline?
•	The study also examines how recursive and sentence-based chunking perform relative to these two approaches.
1.4 Research Objectives
•	The objectives of this research are:
•	To implement four commonly used document chunking strategies.
•	To evaluate their retrieval performance using a shared embedding model.
•	To compare retrieval accuracy and ranking quality using standard information retrieval metrics.
•	To investigate whether semantic chunking provides measurable improvements over fixed-size chunking.
•	To identify potential trade-offs between chunking complexity and retrieval effectiveness.
1.5 Research Hypothesis
•	The study investigates the following hypotheses:
•	Semantic chunking does not produce a statistically significant improvement in retrieval performance compared with fixed-size chunking.
•	Semantic chunking produces a statistically significant improvement in retrieval performance compared with fixed-size chunking.
•	These hypotheses require statistical testing on appropriately validated datasets before either can be accepted or rejected.
________________________________________
2. Related Work
2.1 Retrieval-Augmented Generation
•	Lewis et al. introduced Retrieval-Augmented Generation as a framework that combines parametric language models with non-parametric external knowledge retrieval.
•	Their work demonstrated how external document retrieval can complement language model generation for knowledge-intensive tasks.
•	RAG has subsequently become an important architecture for applications involving document question answering, enterprise knowledge management, and domain-specific conversational systems.
2.2 Dense Passage Retrieval
•	Karpukhin et al. introduced Dense Passage Retrieval (DPR), which uses neural representations of questions and passages to retrieve relevant textual information.
•	Dense retrieval provides an important foundation for embedding-based retrieval systems, where semantic similarity is used to identify relevant documents.
2.3 Sentence-BERT
•	Reimers and Gurevych introduced Sentence-BERT, a framework for generating sentence embeddings suitable for semantic similarity comparison.
•	Sentence embeddings provide a practical foundation for comparing textual segments and implementing embedding-based retrieval pipelines.
2.4 Research Motivation
•	Although retrieval quality is influenced by multiple components, chunking determines the textual units that are represented and retrieved.
•	Different chunking strategies may produce different retrieval outcomes depending on document structure and query characteristics.
•	This study investigates these differences through a controlled comparative framework.
________________________________________
3. Methodology
3.1 Proposed Framework
•	A comparative benchmarking framework is implemented to evaluate four document chunking strategies.
•	The overall pipeline consists of:
•	Input Documents → Chunk Generation → Embedding Generation → Query Embedding → Similarity Calculation → Document Ranking → Evaluation
•	Each chunking strategy is evaluated using the same embedding model and general retrieval procedure.
3.2 Chunking Strategies
3.2.1 Fixed-Size Chunking
•	Fixed-size chunking divides a document into segments containing a predefined number of characters or tokens, depending on the implementation.
•	An overlap between consecutive chunks may be introduced to retain some contextual information.
•	This method is computationally straightforward and provides predictable chunk lengths.
3.2.2 Recursive Chunking
•	Recursive chunking uses a hierarchical splitting approach.
•	It attempts to divide documents using larger structural boundaries before moving to smaller separators.
•	For example, it may prioritize paragraph boundaries, followed by sentence boundaries and smaller text separators.
•	The objective is to preserve document structure while maintaining manageable chunk sizes.
3.2.3 Sentence-Based Chunking
•	Sentence-based chunking divides documents according to sentence boundaries.
•	Multiple complete sentences may be grouped together until the configured chunk-size limit is reached.
•	This method attempts to reduce the possibility of splitting sentences across separate chunks.
3.2.4 Semantic Chunking
•	Semantic chunking uses embedding-based similarity to identify changes in meaning between consecutive text segments.
•	The approach compares neighboring sentence representations and identifies potential boundaries when semantic similarity falls below a configured threshold.
•	The objective is to group semantically related information into coherent chunks.
3.3 Embedding Model
•	The framework uses the following embedding model:
•	sentence-transformers/all-MiniLM-L6-v2
•	The model converts textual documents and user queries into dense numerical representations.
•	Similarity between normalized embeddings is calculated using the dot product:
•	[
Similarity(Q,D)=Q\cdot D
]
•	Where:
•	(Q) represents the query embedding.
•	(D) represents a document embedding.
•	Higher similarity scores indicate greater similarity between the corresponding vector representations.
3.4 Experimental Configuration
•	The preliminary implementation uses the following configuration:
Parameter	Value
Embedding model	all-MiniLM-L6-v2
Configured chunk size	300
Configured overlap	40
Semantic threshold	0.45
Retrieval K	3
Chunking strategies	4
Similarity method	Cosine similarity
•	The unit of chunk size and overlap follows the current implementation and should be explicitly documented in the final experimental version.
3.5 Evaluation Metrics
•	Four information retrieval metrics are used.
Precision@K
•	Precision@K measures the proportion of retrieved documents that are relevant.
•	[
Precision@K=\frac{\text{Relevant Retrieved Documents}}{K}
]
Recall@K
•	Recall@K measures the proportion of all relevant documents retrieved within the top K results.
•	[
Recall@K=\frac{\text{Relevant Retrieved Documents}}{\text{Total Relevant Documents}}
]
Mean Reciprocal Rank
•	MRR measures the reciprocal rank of the first relevant retrieved result, averaged across queries.
•	[
MRR=\frac{1}{N}\sum_{i=1}^{N}\frac{1}{rank_i}
]
•	Where (N) is the number of queries and (rank_i) represents the position of the first relevant result for query (i).
Normalized Discounted Cumulative Gain
•	nDCG measures ranking quality by assigning greater importance to relevant documents appearing at higher positions.
•	[
nDCG@K=\frac{DCG@K}{IDCG@K}
]
•	These metrics provide complementary perspectives on retrieval accuracy and ranking quality.
________________________________________
4. Experimental Results
4.1 Preliminary Performance Comparison
•	The initial benchmark produced the following results:
Chunking Strategy	Precision	Recall	MRR	nDCG
Fixed-size	0.993000	0.297900	0.996950	0.993538
Recursive	0.988667	0.296600	0.993233	0.989245
Semantic	0.968933	0.290680	0.976750	0.968879
Sentence-based	0.982433	0.294730	0.987583	0.982569
4.2 Performance Analysis
•	The preliminary results indicate that fixed-size chunking obtained the highest scores across all four evaluation metrics.
•	Recursive chunking demonstrated the second-highest performance, followed by sentence-based chunking.
•	Semantic chunking produced comparatively lower scores under the current experimental configuration.
•	The differences between fixed-size and semantic chunking are:
Metric	Fixed-size	Semantic	Difference
Precision	0.993000	0.968933	0.024067
Recall	0.297900	0.290680	0.007220
MRR	0.996950	0.976750	0.020200
nDCG	0.993538	0.968879	0.024659
•	These observations suggest that semantic chunking did not improve retrieval performance in the current experiment.
•	However, the results are specific to the current dataset, embedding model, and configuration.
4.3 Interpretation
•	The initial experiment provides evidence that simpler chunking strategies can perform competitively with more sophisticated approaches.
•	Semantic chunking may offer advantages when document structure and semantic relationships are important, but these potential advantages must be evaluated empirically.
•	The results should not be generalized beyond the current experimental conditions.
________________________________________
5. Discussion
•	The findings highlight the importance of experimentally evaluating chunking strategies rather than assuming that greater algorithmic complexity leads to better retrieval.
•	Fixed-size chunking may be effective when document structures are relatively consistent and the embedding model can adequately represent the resulting text segments.
•	Recursive chunking may provide a useful compromise between structural preservation and implementation simplicity.
•	Sentence-based chunking attempts to preserve complete linguistic units, while semantic chunking introduces meaning-based segmentation.
•	The observed performance differences may be influenced by the synthetic nature of the current dataset, relevance-label construction, chunk boundaries, and embedding model characteristics.
•	Consequently, additional experiments are required to determine whether these trends persist across more diverse datasets.
________________________________________
6. Limitations
•	The current prototype has several limitations.
6.1 Synthetic Dataset
•	The current dataset is synthetically generated and may not represent the complexity of real-world documents.
6.2 Relevance Labels
•	The relevance labels are automatically generated using topic membership. Documents within the same topic are not necessarily relevant to every question in that topic.
6.3 Single Embedding Model
•	Only one embedding model is used in the current experiment. Other models may produce different retrieval results.
6.4 Limited Parameter Exploration
•	The preliminary experiment uses a limited set of chunk-size and semantic-threshold configurations.
6.5 Statistical Validation
•	Repeated experiments, confidence intervals, and statistical significance tests have not yet been completed.
6.6 Retrieval-Only Evaluation
•	The current framework evaluates retrieval performance rather than generated answer quality. It does not establish whether one chunking method produces more accurate final RAG responses.
________________________________________
7. Future Work
•	Future research will investigate the following improvements:
1.	Evaluate the framework using real-world document collections.
2.	Develop independently validated query-document relevance labels.
3.	Compare multiple chunk sizes and overlap configurations.
4.	Evaluate different embedding models.
5.	Measure chunk-generation time and retrieval latency.
6.	Perform repeated experiments using different query samples.
7.	Calculate standard deviations and confidence intervals.
8.	Extend the framework to evaluate answer quality using RAG-specific evaluation metrics.
•	These improvements will help establish a more comprehensive understanding of the relationship between chunking strategies and RAG retrieval performance.
________________________________________
8. Conclusion
•	This study presents a preliminary comparative evaluation of four document chunking strategies used in Retrieval-Augmented Generation systems.
•	The evaluated methods include fixed-size, recursive, sentence-based, and semantic chunking.
•	In the initial experiment, fixed-size chunking achieved the highest scores across Precision@K, Recall@K, MRR, and nDCG, while semantic chunking obtained comparatively lower scores.
•	The results indicate that semantic chunking does not necessarily improve retrieval performance under every experimental configuration.
•	However, the synthetic dataset and automatically generated relevance labels limit the conclusions that can be drawn from this experiment.
•	Further validation using real-world documents, independently verified relevance labels, multiple embedding models, and repeated experiments is necessary before making general claims about the effectiveness of semantic chunking.
________________________________________
References
•	[1] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," Advances in Neural Information Processing Systems, 2020.
•	[2] V. Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering," Proceedings of EMNLP, 2020.
•	[3] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," Proceedings of EMNLP-IJCNLP, 2019.
•	[4] C. D. Manning, P. Raghavan, and H. Schütze, Introduction to Information Retrieval. Cambridge University Press, 2008.
________________________________________
•	Research status: Preliminary experimental prototype. The reported metrics require verification, and the dataset and relevance labels require further validation before submission.

