import unittest
from tempfile import TemporaryDirectory
from evaluation import *


class SearchTests(unittest.TestCase):
    def test_split(self):
        rows = read_csv(DATA/"manifest.csv")
        self.assertEqual(len(rows),8168)
        self.assertEqual(sum(audit(rows).values()),8168)
        self.assertEqual(hashlib.sha256((DATA/"manifest.csv").read_bytes()).hexdigest(),
                         "5244d66be3cc355bfbd9db66a89ead1be1800fb27e7ae041ef6db23fbb4b2160")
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
        self.assertEqual(metrics(ranks(a))["hits"],238)
        for i,row in enumerate(rows):
            top = [rows[j]["sku"] for j in top_five(a[i],i)]
            self.assertEqual(top,[row["sku"+str(j)] for j in range(1,6)])
            self.assertEqual(len(set(top)),5)
            self.assertNotIn(i,top_five(a[i],i,True))


if __name__=="__main__":
    unittest.main()
