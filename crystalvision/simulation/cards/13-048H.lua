-- Balthier (13-048H): When Balthier enters the field, choose 1 [Job (Sky
-- Pirate)] Forward of cost 2 or less in your Break Zone. Play it onto the
-- field.
-- Dull 2 active [Job (Sky Pirate)]: Choose 1 [Job (Sky Pirate)] Forward. Until
-- the end of the turn, it gains +2000 power and Haste.
-- BLOCKED (not scripted): "Dull 2 active [Job (Sky Pirate)]: ..." (needs a
-- "dull N Characters" cost)
return {
    on_enter = function(ctx)
        local held = {}
        for _, mine in ipairs(ctx:all_matching({ scope = "mine" })) do
            if not mine:card().generic then held[#held + 1] = mine:card_name() end
        end
        local cards = ctx:select_cards({ kind = "Forward", job = "Sky Pirate", max_cost = 2, exclude_name = held })
        if cards[1] then ctx:play_card(cards[1]) end
    end,
}
