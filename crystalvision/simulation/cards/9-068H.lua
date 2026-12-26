-- Mist Dragon (9-068H): Select 1 of the 3 following actions.
-- "Choose 1 Summon of cost 5 or less. Cancel its effect."
-- "Choose 1 Forward you control. Dull it. During this turn, if it is dealt
-- damage, the damage becomes 0 instead."
-- "Remove all the cards in your opponent's Break Zone from the game. Draw 1
-- card."
-- BLOCKED (not scripted): the second action (needs a "damage becomes 0 this
-- turn" effect on one Forward)
local function cheap(item) return item.card.cost <= 5 end
return {
    on_play = function(ctx)
        local summon = false
        for item in python.iter(ctx.game.state.stack) do
            if item.kind == "summon" and cheap(item) then summon = true end
        end
        local mode = ctx:select_mode({
            "Cancel a Summon of cost 5 or less.",
            "Remove your opponent's Break Zone from the game. Draw 1 card.",
        }, { summon, true })
        if mode == 1 then
            ctx:cancel_summon(cheap)
        elseif mode == 2 then
            for _, card in ipairs(ctx:cards({ scope = "opponent" })) do
                ctx:remove_card_from_game(card)
            end
            ctx:draw(1)
        end
    end,
}
