import psycopg2 

conn = psycopg2.connect(
   database="Deneme",
    user='postgres',
    password='postgres',
    host='5.tcp.eu.ngrok.io',
    port= '13764'
)

cur = conn.cursor()
cur.execute("SELECT * FROM deneme_table.channels")
print(cur.fetchall())