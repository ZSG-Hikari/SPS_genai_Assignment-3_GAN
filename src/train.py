import torch, torch.optim as optim
from pathlib import Path
from .models import Generator, Discriminator, weights_init_dcgan
from .losses import d_loss, g_loss
from .data import mnist_loader
from .utils import set_seed, ensure_dir, save_grid

def main():
    seed=42; set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nz=100; batch=128; epochs=20
    lr=2e-4; beta1=0.5; beta2=0.999; real_smooth=0.9

    dl = mnist_loader("./data", batch, 2, True)
    G = Generator(nz).to(device); D = Discriminator().to(device)
    G.apply(weights_init_dcgan); D.apply(weights_init_dcgan)

    optG = optim.Adam(G.parameters(), lr=lr, betas=(beta1, beta2))
    optD = optim.Adam(D.parameters(), lr=lr, betas=(beta1, beta2))

    ensure_dir("checkpoints"); ensure_dir("samples")

    for ep in range(1, epochs+1):
        for i,(x,_) in enumerate(dl, start=1):
            x = x.to(device)
            # --- Train D ---
            with torch.no_grad():
                z = torch.randn(x.size(0), nz, device=device)
                fake = G(z)
            D.zero_grad(set_to_none=True)
            d_real = D(x)
            d_fake = D(fake)
            ld = d_loss(d_real, d_fake, real_smooth)
            ld.backward(); optD.step()

            # --- Train G ---
            z = torch.randn(x.size(0), nz, device=device)
            G.zero_grad(set_to_none=True)
            fake = G(z)
            lg = g_loss(D(fake))
            lg.backward(); optG.step()

            if i % 100 == 0:
                print(f"Epoch {ep:02d} [{i:04d}/{len(dl)}] D:{ld.item():.3f} G:{lg.item():.3f}")

        with torch.no_grad():
            z = torch.randn(64, nz, device=device)
            save_grid(G(z), f"samples/epoch_{ep:03d}.png", ncol=8)

    torch.save(G.state_dict(), "checkpoints/G_mnist.pth")
    torch.save(D.state_dict(), "checkpoints/D_mnist.pth")
    print("✅ Training done. Weights saved to checkpoints/")

if __name__ == "__main__":
    main()
