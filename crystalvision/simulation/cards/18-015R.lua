-- Ramza (18-015R): Warp 2 -- 《火》《1》
-- When Ramza enters the field, choose 1 [Job (Knight)] of cost 5 or less in
-- your Break Zone. Play it onto the field.
-- Dull 4 active [Job (Knight)]: Choose 1 Forward opponent controls. Break it.
-- Ramza deals your opponent 1 point of damage.
-- BLOCKED (not scripted): "Warp 2 -- 《火》《1》" (Warp is not modelled);
-- "Dull 4 active [Job (Knight)]: ..." (needs a "dull N Characters" cost)
return {
    on_enter = function(ctx)
        local held = {}
        for _, mine in ipairs(ctx:all_matching({ scope = "mine" })) do
            if not mine:card().generic then held[#held + 1] = mine:card_name() end
        end
        local cards = ctx:select_cards({ kind = "Character", job = "Knight", max_cost = 5, exclude_name = held })
        if cards[1] then ctx:play_card(cards[1]) end
    end,
}
