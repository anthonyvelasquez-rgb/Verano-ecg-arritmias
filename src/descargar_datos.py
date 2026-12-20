import wfdb

# Descarga la base MIT-BIH Arrhythmia desde PhysioNet a la carpeta data/
wfdb.dl_database('mitdb', 'data/mitdb')
print('Descarga completa')
