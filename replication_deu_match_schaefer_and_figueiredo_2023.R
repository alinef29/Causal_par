## Materiais de Replicação
## Deu Match? Uma introdução às técnicas de pareamento 
## RBCS (2024)
## Bruno Schafer e Dalson Figueiredo

# Configurações iniciais --------------
rm(list = ls()) 
options(digits=4)
options(scipen=999)

# Pacotes -----------------------------
# Esse comando instala todos os pacotes necessários para reprodução dos resultados
if (!require("pacman")) install.packages("pacman")
pacman::p_load(ggdag,
               dplyr,
               ggplot2,
               readr,
               openxlsx,
               readxl,
               janitor,
               MatchIt,
               jtools,
               stargazer,
               sjPlot,
               texreg)

# Figura 1 ----------------------------------------------------------------
# Grafo direto e acíclico hipotético
set.seed(666) # define a raiz para garantir exatamente a mesma figura 
z_dag <- dagify(y ~ x1 + z1 + z2,
                x1 ~ z1,
                labels = c("y" = "y",
                           "x1" = "x1",
                           "z1" = "z1",
                           "z2" = "z2"),
                latent = "z1",
                exposure = "x1",
                outcome = "y") %>% 
  tidy_dagitty()

z_dag 

ggdag(z_dag, text = FALSE, use_labels = "label", 
      text_size = 9)  + theme_void() +
  theme(text = element_text(size=20))
 
remove(z_dag) 

citation("ggdag")

# Dados -------------------------------------------------------------------

### Definir a pasta aonde estao os arquivos

cand_dep <- read.xlsx("v_c.xlsx")

cand_dep <- clean_names(cand_dep) # padronização do nome das variáveis

cand_dep$votos <- as.numeric(cand_dep$votos) # transformação em var numérica

cand_dep <- cand_dep %>% dplyr::mutate(votos_per = (votos/eleitorado_1)*100) # calculo da variável dependente

cand_dep <- cand_dep %>% dplyr::select(ano_eleicao, ano_2018, descricao_cargo, votos_per, 
                                       politico_profissional_estadual_nacional, branco, total_bens,
                                       eleitorado_1, ideo_imputed, forca_partidaria, soma_campanha_ipca,
                                       eleito, homem) # redução da complexidade do banco de dados


cand_dep <- subset(cand_dep, c(cand_dep$ano_eleicao >= 2014 &
                                 cand_dep$descricao_cargo == "DEPUTADO FEDERAL")) # filtrar apenas dep federal


cand_dep$mulher <- as.factor(ifelse(cand_dep$homem == 0, 1, 0)) # criação da variável de genero 

### Definição das variaveis de Controle
## Receita de campanha
## Político
## Branco
## Ano
## Bens
## Força partidária
## Ideologia
## Eleitorado

cand_dep$soma_campanha_ipca <- as.numeric(cand_dep$soma_campanha_ipca) # transformação em variável numérica

cand_dep <- cand_dep %>% dplyr::mutate(soma_eleitor = soma_campanha_ipca/eleitorado_1) # normalização da variável pela quantidade de votos

cand_dep$politico <- as.numeric(cand_dep$politico_profissional_estadual_nacional)

cand_dep$branco <- as.numeric(cand_dep$branco)

cand_dep$ano_2018 <- as.numeric(cand_dep$ano_2018)

cand_dep$total_bens <- as.numeric(cand_dep$total_bens)

cand_dep <- cand_dep %>%
  mutate(bens_total_ipca = if_else(is.na(total_bens), 0, total_bens))

cand_dep$log_bens <- log(cand_dep$bens_total_ipca + 1)

cand_dep$for_par <- as.numeric(cand_dep$forca_partidaria)

cand_dep$ideologia <- as.numeric(cand_dep$ideo_imputed)

cand_dep$eleitorado <- log(cand_dep$eleitorado_1)

#### Data Cleaning = Limpeza do banco de dados

cand_dep_NA <- cand_dep %>% dplyr::select(ano_eleicao, ano_2018,
                                       mulher, politico, branco,log_bens, eleitorado, 
                                       ideologia, for_par, soma_eleitor, votos_per) %>% na.omit() # base de referencia

remove(cand_dep)

## Gráfico 3

plot_data <- cand_dep_NA %>% 
  mutate(genero = factor(mulher, labels = c("Man", "Woman")),
         eleicao = factor(ano_2018, labels = c("2014", "2018"))) %>% 
  group_by(genero, eleicao) %>% 
  summarize(media_votos = mean(votos_per),
            dp_votos = sd(votos_per) / sqrt(n()),
            upper = media_votos + (-1.96 * dp_votos),
            lower = media_votos + (1.96 * dp_votos)) 

plot_data

md_1 <- ggplot(plot_data, aes(x = eleicao, y = media_votos, color = genero)) +
  geom_pointrange(aes(ymin = lower, ymax = upper), size = 1) + 
  # The group = highearn here makes it so the lines go across categories
  geom_line(aes(group = genero))

md_1 + theme_bw() +
  labs(x = "",
       y = "Average Percentage of Votes") +
  theme(legend.title=element_blank()) +
  theme(text = element_text(size = 25))


# Pareamento
# Método: CEM
# Estimador: ATE


match1 <- matchit(mulher ~ politico + branco +
                    log_bens + eleitorado + ideologia + for_par + soma_eleitor + ano_2018, 
                  data = cand_dep_NA, method = 'cem', estimand = 'ATE')


summary(match1, un=FALSE)

plot(summary(match1)) # Figura 4: Balanceamento das covariáveis grupo de tratamento e controle (CEM)
plot(summary(match1), abs = FALSE)
plot(summary(match1), abs = TRUE)

matched_df1 <- match.data(match1) 

# Pareamento
# Método: nearest
# Distância: glm
# PSM

match2 <- matchit(mulher ~ politico + branco +
                    log_bens + eleitorado + ideologia + for_par + soma_eleitor + ano_2018, 
                  data = cand_dep_NA, method = "nearest", distance ="glm",
                  ratio = 1, replace = FALSE)

summary(match2)

plot(match2, type = "jitter", interactive = FALSE)
plot(summary(match2))
plot(summary(match2), abs = FALSE)

plot(summary(match2), abs = TRUE) # Figura 5: Balanceamento das covariáveis grupo de tratamento e controle (PSM)

matched_df2 <- match.data(match2) 


# Modelos de Regressão

modelo_1 <- lm(votos_per ~ mulher, data = cand_dep_NA) # base original

summary(modelo_1)

modelo_2 <- lm(votos_per ~ mulher, data = matched_df1) # pareamento CEM

summary(modelo_2)

modelo_3 <- lm(votos_per ~ mulher, data = matched_df2) # pareamento PSM

summary(modelo_3)

# Representação gráfica dos coeficientes

plot_summs(modelo_1, modelo_2, modelo_3)

plot_summs(modelo_1, modelo_2, modelo_3, plot.distributions = TRUE)

plot_summs(modelo_1, modelo_2, modelo_3, plot.distributions = TRUE,
           model.names = c("Completo", "CEM", "PSM"))

plot_summs(modelo_1, modelo_2, plot.distributions = TRUE,
           model.names = c("Completo", "CEM"))

plot_summs(modelo_1, modelo_2, plot.distributions = TRUE,
           model.names = c("Completo (Modelo 1)", "CEM (Modelo 3)"))


##### Inclusão das variáveis de controle

modelo_11 <- lm(votos_per ~ mulher + politico + branco +
                  log_bens + eleitorado + ideologia + for_par + soma_eleitor + ano_2018, 
                data = cand_dep_NA) # base original

summary(modelo_11)



