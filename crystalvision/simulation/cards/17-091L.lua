-- Exdeath (17-091L): If there are 10 or more cards removed from the game,
-- Exdeath gains +2000 power.
-- When Exdeath enters the field, remove all the Characters in each player's
-- Break Zone from the game.
-- At the end of each of your turns, if there are 20 or more cards removed from
-- the game, your opponent selects 1 Character they control. Remove it from the
-- game.
-- BLOCKED (not scripted): "At the end of each of your turns, if there are 20 or
-- more cards removed from the game, ..." (needs an end-of-turn trigger)
return {
    power_grants = {
        {
            amount = 2000, scale = "self",
            condition = { zone = "removed_from_game", scope = "all", min = 10 },
        },
    },
    on_enter = function(ctx)
        for _, card in ipairs(ctx:cards({ scope = "all", kind = "Character" })) do
            ctx:remove_card_from_game(card)
        end
    end,
}
