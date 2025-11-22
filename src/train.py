from src.model import loss_function


def train(model, dataloader, optimizer, device):
    model.train()
    train_loss = 0
    for batch_idx, (data, _) in enumerate(dataloader):
        data = data.to(device)
        optimizer.zero_grad()
        recon, mu, logvar = model(data)
        loss = loss_function(recon, data, mu, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
        if batch_idx % 100 == 0:
            print(f'Batch {batch_idx}/{len(dataloader)} Loss: {loss.item()/len(data):.4f}')
    avg_loss = train_loss / len(dataloader.dataset)
    print(f'====> Average training loss: {avg_loss:.4f}')
