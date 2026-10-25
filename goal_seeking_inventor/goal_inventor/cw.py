"""Optional ZCA whitening with orthogonal alignment to supplied concept labels.

This operates on existing numeric embeddings. It is NOT a trained neural
Concept Whitening layer, and it does not create concepts from text. The goal
seeking engine uses explicit model concepts and requires none of this module.
"""


class AlignedWhitening:
    def fit(self, embeddings, concept_labels):
        import numpy as np
        x,y = np.asarray(embeddings,dtype=float),np.asarray(concept_labels,dtype=float)
        if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not 1<=y.shape[1]<=x.shape[1] or len(x)<=x.shape[1]:
            raise ValueError("Need N>D embeddings [N,D] and aligned labels [N,K], 1<=K<=D")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Inputs must be finite")
        self.mean = x.mean(axis=0)
        centered = x-self.mean
        eigenvalues,eigenvectors = np.linalg.eigh(centered.T@centered/(len(x)-1))
        if eigenvalues.min()<1e-10:
            raise ValueError("Embeddings must have full column rank for this whitening transform")
        self.whitener = (eigenvectors/eigenvalues**0.5)@eigenvectors.T
        z = centered@self.whitener
        self.label_mean,self.label_std = y.mean(axis=0),y.std(axis=0,ddof=1)
        if (self.label_std<1e-10).any():
            raise ValueError("Concept labels must not be constant")
        self.n_concepts = y.shape[1]
        target = np.zeros_like(z)
        target[:,:self.n_concepts] = (y-self.label_mean)/self.label_std
        u,_,vt = np.linalg.svd(z.T@target)
        self.rotation = u@vt
        return self

    def transform(self, embeddings):
        import numpy as np
        if not hasattr(self,"rotation"):
            raise ValueError("Fit the transform first")
        x = np.asarray(embeddings,dtype=float)
        if x.ndim!=2 or x.shape[1]!=len(self.mean) or not np.isfinite(x).all():
            raise ValueError("Invalid embedding dimensions or values")
        return (x-self.mean)@self.whitener@self.rotation

    def save(self, path):
        import numpy as np
        np.savez(path,mean=self.mean,whitener=self.whitener,rotation=self.rotation,
                 label_mean=self.label_mean,label_std=self.label_std,n_concepts=self.n_concepts)

    @classmethod
    def load(cls, path):
        import numpy as np
        result = cls()
        with np.load(path,allow_pickle=False) as data:
            for name in ("mean","whitener","rotation","label_mean","label_std"):
                setattr(result,name,data[name])
            result.n_concepts = int(data["n_concepts"])
        return result
