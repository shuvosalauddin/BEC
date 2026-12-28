set term postscript eps enhanced color "Times-Roman" 35
set output "fig.eps"
set notitle
set tics out
unset key
set pm3d map
set cbtics offset -1.2,0 tc  lt 1
set xtics 3 offset 0,.75  tc lt 1    
set ytics 3 offset 1,0     tc  lt 1  
set mxtics 3    
set mytics 3   
set xrange[-6:6]
set yrange[-6:6] 
set palette defined (  1 "black", 2 "red", 3 "magenta",4 "green", 5 "yellow", 6 "pink",7 "white" ) 
set size square 
set xlabel "{/Times-Italic=40 x}" offset 0,1.2  tc  lt 1 
set ylabel "{{/Times-Italic=40 y}" offset 1.2,0  tc  lt 1
set colorbox
splot 'im3d-den-10.txt'  us ($2):($1):($3)
