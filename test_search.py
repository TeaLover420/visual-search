import unittest
from tempfile import TemporaryDirectory
from evaluation import *


class SearchTests(unittest.TestCase):
    def test_split(self):
        rows = read_csv(DATA/"manifest.csv")
        self.assertEqual(len(rows),7517)
        self.assertEqual(sum(audit(rows).values()),7517)
        self.assertEqual(hashlib.sha256((DATA/"manifest.csv").read_bytes()).hexdigest(),
                         "a2fa908bd2ce1f90ad0c71d53d676ed9194e76a88c084b6727686ab88e9bae5e")
        for field in ("sku","family","image_id","sha256"):
            broken = [r.copy() for r in rows]
            next(r for r in broken if r["split"]=="test")[field] = rows[0][field]
            with self.assertRaises(ValueError):
                audit(broken)

    def test_metrics(self):
        m = metrics(np.array([1,2,6,11]))
        self.assertEqual((m["hit1"],m["recall5"],m["precision5"]),(.25,.5,.1))
        self.assertAlmostEqual(m["ndcg10"],(1+1/np.log2(3)+1/np.log2(7))/4)
        nd,p,r = graded([1,2]+[0]*18)
        self.assertAlmostEqual(nd,(1+3/np.log2(3))/(3+1/np.log2(3)))
        self.assertEqual((p,r),(.2,1.))
        self.assertEqual(graded([0]*20),[None]*3)

    def test_order(self):
        a = np.array([3,5,4,0,2,1,1])
        self.assertEqual(top_five(a,1).tolist(),[1,2,0,4,5])
        self.assertEqual(top_five(a,1,True).tolist(),[2,0,4,5,6])

    def test_corrupt(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp).resolve()/"broken.jpg"
            p.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError,"Повреждено фото"):
                pixels({"path":str(p),"sha256":"0"*64})

    def test_gradient(self):
        net = resnet18(weights=None)
        net.fc = nn.Identity()
        unfreeze(net,1)
        z = F.normalize(net(torch.randn(4,3,64,64)))
        self.assertEqual(z.shape,(4,512))
        objective(z).backward()
        self.assertIsNone(net.conv1.weight.grad)
        grad=net.layer4[0].conv1.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum()>0)

    def test_pairs(self):
        z=torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
        self.assertLess(objective(z),objective(z[[0,2,1,3]]))

    def test_saved_ranking(self):
        a = np.load("results/scores.npy")
        rows = read_csv("results/ranks.csv")
        self.assertEqual(a.shape,(317,317))
        self.assertEqual(len(set(r["sku"] for r in rows)),317)
        self.assertEqual(metrics(ranks(a))["hits"],236)
        for i,row in enumerate(rows):
            top = [rows[j]["sku"] for j in top_five(a[i],i)]
            self.assertEqual(top,[row["sku"+str(j)] for j in range(1,6)])
            self.assertEqual(len(set(top)),5)
            self.assertNotIn(i,top_five(a[i],i,True))


    def test_manifest_reproduction(self):
        from prepare import reproduce, read, pools
        src=read(DATA/"source_manifest.csv")
        self.assertEqual(reproduce(src),src)
        skipped={r["sku"] for r in read(DATA/"excluded.csv")}
        final=[r for r in src if r["sku"] not in skipped]
        self.assertEqual(final,read(DATA/"manifest.csv"))
        for part in ("validation","test"):
            self.assertEqual(pools(final,part),read(DATA/f"pairs_{part}.csv"))

    def test_titles(self):
        rows=read_csv(DATA/"manifest.csv")
        i=next(i for i,r in enumerate(rows) if r["split"]=="test")
        rows[i]["title"]=rows[0]["title"]
        with self.assertRaisesRegex(ValueError,"Название"): audit(rows)

    def test_alternatives(self):
        matrix=np.load("results/scores.npy")
        sku=[r["sku"] for r in read_csv("results/ranks.csv")]
        alt=read_csv("results/alternatives_cnn.csv")
        self.assertEqual(len(alt),5*len(sku))
        for i,s in enumerate(sku):
            rows=alt[5*i:5*i+5]
            self.assertTrue(all(r["query_sku"]==s for r in rows))
            selected=[r["candidate_sku"] for r in rows]
            self.assertNotIn(s,selected)
            self.assertEqual(len(set(selected)),5)
            self.assertEqual(selected,[sku[j] for j in top_five(matrix[i],i,True)])
        # Смена меток категорий никак не нужна функции ранжирования.
        self.assertEqual(top_five(np.array([.9,.8,.7,.6,.5,.4]),0,True).tolist(),[1,2,3,4,5])
        with self.assertRaises(ValueError): top_five(np.array([0,np.nan]),0)

    def test_choice(self):
        trials=[dict(name=k,recall5=r,analog_ndcg10=a,ndcg10=.6) for k,r,a in
                [("last",.72,.95),("two",.74,.8),("all",.76,.7),("frozen",.82,.9)]]
        self.assertEqual(pick(trials)["name"],"two")

    def test_pools(self):
        from review import assess,make_pool
        from types import SimpleNamespace
        folder=Path("results")
        self.assertEqual(make_pool(folder),read_csv(DATA/"top_pool.csv"))
        report=assess(folder,DATA/"top_ai.csv")
        self.assertEqual(report["cnn"]["positions"],150)
        self.assertEqual(report["cnn"]["close"],16)
        rows=read_csv(DATA/"manifest.csv")
        slots=defaultdict(dict)
        for i,r in enumerate(rows):
            if r["split"]=="test": slots[r["sku"]][r["role"]]=i
        indices=np.array([[slots[s]["query"],slots[s]["gallery"]] for s in sorted(slots)])
        c=SimpleNamespace(rows=rows,splits={"test":indices})
        matrix=np.load(folder/"scores.npy")
        values=analogs(matrix,c,"test")
        self.assertAlmostEqual(values["ndcg10"],0.666679334603839)
        self.assertEqual(values["precision5_excluded"],24)
        with self.assertRaises(ValueError):analogs(matrix,c,"test",DATA/"labels_validation_ai.csv")

    def test_gradient_depths(self):
        for depth,active in [(1,[False,False,False,True]),(2,[False,False,True,True]),(4,[True]*4)]:
            net=resnet18(weights=None)
            net.fc=nn.Identity()
            unfreeze(net,depth)
            self.assertEqual([next(layer.parameters()).requires_grad for layer in
                              (net.layer1,net.layer2,net.layer3,net.layer4)],active)
            self.assertEqual(net.conv1.weight.requires_grad,depth==4)


if __name__=="__main__":
    unittest.main()
