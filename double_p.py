import torch
import math
import numpy as np
from cuml.cluster import KMeans
from operator import itemgetter

class double_p():
    def __init__(
        self,
    )->None:
        None

    def clustering(
        self,
        cluster_num,
        data,
        dim,
        diff,
        max_iter,
        device
    ):
        init_assignments = torch.randint(0, len(data[0][0]), (len(data), len(data[0]), cluster_num)).unsqueeze(-1).repeat(1,1,1,dim).to(device)
        centers = torch.gather(data, dim = 2, index = init_assignments)
        sizes = torch.zeros([len(data), len(data[0]), cluster_num]).to(device)
        dist = torch.cdist(data, centers)
        assignments = torch.argmin(dist, -1)
        j = 0
        while j < max_iter:
            new_centers = torch.zeros([len(data), len(data[0]), cluster_num, dim]).to(device)
            for i in range(cluster_num):
                current_cluster = (assignments.squeeze(-1) == i)
                size = torch.sum(current_cluster, -1)
                sizes[:,:,i] = size
                cluster_group = torch.gather(data, 2, torch.argsort(current_cluster, descending= True)[:,:,:torch.max(size)].unsqueeze(-1).repeat(1,1,1,dim))
                new_centers[:,:,i] = torch.sum(cluster_group, dim = 2)/size.unsqueeze(-1).repeat(1,1,dim)
            dist = torch.linalg.norm(centers - new_centers, dim = -1)
            if torch.max(dist) <= diff:
                return new_centers, assignments, sizes
            centers = new_centers
            dist = torch.cdist(data, centers)
            j += 1
        return centers, assignments, sizes

    def grouping(
        self,
        K,
        V,
        Q,
        cluster_num,
        p1,
        p2,
        dim,
        device,
    ):
        batch_outputs = []
        for i in range(len(K)):
            batch_prefill = []
            for j in range(len(K[i])):
                batch_prefill.append(self.prefill(cluster_num, K[i][j], V[i][j], dim, device))
            G = len(Q[i])/len(K[i])
            head_outputs = []
            for j in range(len(Q[i])):
                current = batch_prefill[math.floor(j/G)]
                A_approx, indexes = self.score_estimation(current[3], Q[i][j], dim, current[4])
                merged = self.fusion(A_approx, indexes, current[3], p1, p2, Q[i][j], current[4], current[0], current[1], current[2], device)
                head_outputs.append(self.attention_output(merged, Q[i][j], dim))
            batch_outputs.append(torch.stack(head_outputs))
        return torch.stack(batch_outputs)
            

    def prefill(
        self,
        cluster_num,
        K,
        V,
        dim,
        device
    ):
        combined_k = [[] for i in range(cluster_num)]
        combined_v = [[] for i in range(cluster_num)]
        V_approx = [torch.zeros([1,dim]) for i in range(cluster_num)]
        sizes = torch.tensor([0]*cluster_num).to(device)
        clusters = KMeans(n_clusters = cluster_num, output_type = 'cupy').fit(K)
        for c in range(len(clusters.labels_)):
            sizes[clusters.labels_[c].item()] += 1
            combined_k[clusters.labels_[c].item()].append(K[c])
            combined_v[clusters.labels_[c].item()].append(V[c])
        for i in range(cluster_num):
            combined_k[i] = torch.stack(combined_k[i])
            combined_v[i] = torch.stack(combined_v[i])
            V_approx[i] = torch.sum(combined_v[i],0)/sizes[i]
        V_approx = torch.stack(V_approx)
        return combined_k, combined_v, V_approx, sizes, torch.tensor(clusters.cluster_centers_).to(device)

    def score_estimation(
        self,
        sizes,
        Q,
        dim,
        centers
    ):
        A_approx = torch.softmax((torch.matmul(Q,centers.T)/torch.sqrt(dim))+torch.log(sizes.repeat(len(Q),1)), dim = 1)
        A_approx, index_sort = torch.sort(A_approx, dim = 1, descending= True)
        return torch.cumsum(A_approx, dim = 1), index_sort
        
    #write better fusion code
    def fusion(
        self,
        A_approx,
        indexes,
        sizes,
        p1,
        p2,
        Q,
        centers,
        combined_k,
        combined_v,
        V_approx,
        device
    ):
        p1_end = torch.argmax((A_approx > p1).to(torch.uint8), dim = 1) + 1
        p2_end = torch.argmax((A_approx > p2).to(torch.uint8), dim = 1) + 1
        kv = [[torch.cat([torch.cat(list(itemgetter(*indexes[q][:p2_end[q]])(combined_k))), torch.stack(list(itemgetter(*indexes[q][p2_end[q]:p1_end[q]])(centers)))]),
               torch.cat([torch.cat(list(itemgetter(*indexes[q][:p2_end[q]])(combined_v))), torch.stack(list(itemgetter(*indexes[q][p2_end[q]:p1_end[q]])(V_approx)))])] for q in range(len(Q))]
        return [kv[q] + [torch.cat([torch.ones(len(kv[q][0]) - len(sizes[indexes[q][p2_end[q]:p1_end[q]]])).to(device), sizes[indexes[q][p2_end[q]:p1_end[q]]]]).unsqueeze(0)] for q in range(len(Q))]

    def attention_output(
        self,
        merged,
        Q,
        dim
    ):
        result = []
        for q in range(len(Q)):
            Z = merged[q][2]*(torch.matmul(Q[q],merged[q][0].T)/torch.sqrt(dim))
            result.append(torch.sum((Z.T * merged[q][1])/torch.sum(Z), 0))
        return torch.stack(result)

K = torch.tensor(np.random.rand(1, 4, 512, 64).astype(np.float32)).to("cuda")
V = torch.tensor(np.random.rand(1, 4, 512, 64).astype(np.float32)).to("cuda")
q = torch.tensor(np.random.rand(1, 32, 1, 64).astype(np.float32)).to("cuda")
dp = double_p()
centers, assignments, sizes  = dp.clustering(10, K, torch.tensor(64).to("cuda"), 0.05, 30, "cuda")
print(centers)
print(assignments)
print(sizes)
#out = dp.grouping(K, V, q, 10, 0.95, 0.7, torch.tensor(64).to("cuda"), "cuda")
#print(out)
#print(out.shape)
