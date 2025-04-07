from telethon import TelegramClient

api_id = 25014959  # Replace with your API ID
api_hash = "4b868b82401c39739dae1cde1f0a2066"  # Replace with your API hash

client = TelegramClient('anon', api_id, api_hash)

async def main():
    await client.start()
    await client.connect()

    # You can print the message history of any chat:
    async for message in client.iter_messages('@inancsalmann'):

        print(message.from_id,message.date, message.text)
        break

with client:
    client.loop.run_until_complete(main())