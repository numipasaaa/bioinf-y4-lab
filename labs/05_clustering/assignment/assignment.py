import numpy as np
from Bio import SeqIO, Phylo
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# Funcție pentru a calcula distanța Hamming între două secvențe
def hamming_distance(seq1, seq2):
    return sum(el1 != el2 for el1, el2 in zip(seq1, seq2))

# Funcție pentru a construi matricea de distanțe
def build_distance_matrix(records):
    n = len(records)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = hamming_distance(str(records[i].seq), str(records[j].seq))
            p_dist = d / len(records[i].seq)
            matrix[i, j] = matrix[j, i] = p_dist
    return matrix

if __name__ == "__main__":
    # Pasul 1: Încărcarea dataset-ului multi-FASTA și arborelui filogenetic
    fastq_file = "your_sequences.fastq"
    tree_file = "tree_numipasaaa_florina-lucaciu.nwk"
    records = list(SeqIO.parse(fastq_file, "fastq"))

    tree = Phylo.read(tree_file, "newick")
    seq_ids = [rec.id for rec in records]

    # Pasul 2: Construirea matricei de distanțe
    distance_matrix = build_distance_matrix(records)
    print("Distance Matrix:\n", distance_matrix)
    # Standardizarea datelor
    scaler = StandardScaler()
    distance_matrix_std = scaler.fit_transform(distance_matrix)
    # PCA pentru reducerea dimensionalității
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(distance_matrix_std)
    # Vizualizarea rezultatelor PCA
    plt.figure(figsize=(8, 6))
    plt.scatter(pca_result[:, 0], pca_result[:, 1])
    plt.title("PCA of Distance Matrix")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.savefig("pca_numipasaaa_florina-lucaciu.png")
    plt.close()
    # Aplicarea metodelor de clustering
    methods = {
        "KMeans": KMeans(n_clusters=9, random_state=42),
        "DBSCAN": DBSCAN(eps=2.5, min_samples=2),
        "Hierarchical": AgglomerativeClustering(n_clusters=9, linkage='average')
    }
    clustering_results = {}
    for name, method in methods.items():
        labels = method.fit_predict(distance_matrix_std)
        clustering_results[name] = labels
        silhouette_avg = silhouette_score(distance_matrix_std, labels)
        print(f"{name} Silhouette Score: {silhouette_avg}")
        # Vizualizarea dendrogramei pentru clustering ierarhic
        if name == "Hierarchical":
            linked = linkage(distance_matrix_std, 'average')
            plt.figure(figsize=(10, 7))
            dendrogram(linked, labels=seq_ids)
            plt.title(f"Dendrogram for Hierarchical Clustering (Silhouette Score: {silhouette_avg:.3f})")
            plt.xlabel("Sequences")
            plt.ylabel("Distance")
            plt.savefig("dendrogram_numipasaaa_florina-lucaciu.png")
            plt.close()
        if name == "KMeans":
            plt.figure(figsize=(8, 6))
            for label in np.unique(labels):
                mask = labels == label
                plt.scatter(pca_result[mask, 0], pca_result[mask, 1], label=f"Cluster {label}")
            plt.title(f"{name} Clustering Results (Silhouette Score: {silhouette_avg:.3f})")
            plt.xlabel("PC1")
            plt.ylabel("PC2")
            plt.legend()
            plt.savefig(f"{name.lower()}_numipasaaa_florina-lucaciu.png")
            plt.close()
        if name == "DBSCAN":
            plt.figure(figsize=(8, 6))
            unique_labels = set(labels)
            for label in unique_labels:
                mask = labels == label
                if label == -1:
                    label_name = "Noise"
                else:
                    label_name = f"Cluster {label}"
                plt.scatter(pca_result[mask, 0], pca_result[mask, 1], label=label_name)
            plt.title(f"{name} Clustering Results (Silhouette Score: {silhouette_avg:.3f})")
            plt.xlabel("PC1")
            plt.ylabel("PC2")
            plt.legend()
            plt.savefig(f"{name.lower()}_numipasaaa_florina-lucaciu.png")
            plt.close()

    # Pasul 3: Compararea clusterelor cu arborele filogenetic
    for name, labels in clustering_results.items():
        print(f"\nClustering Method: {name}")
        cluster_dict = {}
        for seq_id, label in zip(seq_ids, labels):
            cluster_dict.setdefault(label, []).append(seq_id)
        for cluster, members in cluster_dict.items():
            print(f"Cluster {cluster}: {members}")

        # Analiza suprapunerii cu cladele arborelui
        for clade in tree.get_terminals():
            clade_name = clade.name
            for cluster, members in cluster_dict.items():
                if clade_name in members:
                    print(f"Sequence {clade_name} is in Cluster {cluster}")

        # Notă: Analiza detaliată a suprapunerii și discrepanțelor necesită o interpretare biologică suplimentară.
        # Aceasta poate fi realizată în raportul scris.

    # Salvarea arborelui filogenetic adnotat cu clustere
    for name, labels in clustering_results.items():
        for clade in tree.get_terminals():
            seq_id = clade.name
            label = labels[seq_ids.index(seq_id)]
            clade.comment = f"Cluster {label}"
        Phylo.write(tree, f"annotated_tree_{name.lower()}.nwk", "newick")
        plt.figure(figsize=(10, 8), dpi=500)
        plt.title(f"Annotated Phylogenetic Tree with {name} Clustering")
        axes = plt.subplot(1, 1, 1)
        Phylo.draw(tree, do_show=False, axes=axes)
        plt.savefig(f"annotated_tree_{name.lower()}.png")
        plt.close()
    print("Saved annotated trees with clustering results.")