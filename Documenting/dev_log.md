# Title the Journey of Makign the Stargazing predictor

## Section  in learning faze, informatoins i got from the internet 
[text](https://www.skyandtelescope.com/wp-content/uploads/BortleDarkSkyScale.pdf?googsrc=ai-uk) To show the scale used to assess the nights, it is the bortle scale and this one as well [text](https://www.handprint.com/ASTRO/bortle.html)

##writing the ?? inside this line "INSERT INTO locations (name, bortle) VALUES (?, ?)",because we are getting the informations from the api, we are not writing each one ourselves . 
                 
#Learning sample on locations.csv contains 15 locations, 3 per country: a city, somewhere in between, and a dark site, they cover Bortle 1 to 9, sea level to mountain tops, and desert to Arctic. After checking the Light polution on [text](https://www.lightpollutionmap.info/) , and took the middle value  on the bortle scale given by the lightpollutioninmap, this made sure that every city is rated fairly, thought it won't affect how the model trained and future predictions , *

#according to this paper  [text](file:///C:/Users/Wassim/Downloads/1-s2.0-S0022407319308726-main.pdf) , the low clouds are the most important in terms of the sky brightness and clarity, that's why we are keepign the coefficient higher for the low clouds, and gets smaller the higher we go up 