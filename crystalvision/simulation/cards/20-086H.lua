-- Alisaie (20-086H): When Alisaie enters the field, choose 1 [Job (Scion of
-- the Seventh Dawn)] Forward of cost 3 or less in your Break Zone. Play it
-- onto the field.
-- When a Water Forward enters your field, choose 1 Forward opponent controls.
-- Dull it. This effect will trigger only once per turn.
return {
    on_enter = function(ctx)
        local held = {}
        for _, mine in ipairs(ctx:all_matching({ scope = "mine" })) do
            if not mine:card().generic then held[#held + 1] = mine:card_name() end
        end
        local cards = ctx:select_cards({ kind = "Forward", job = "Scion of the Seventh Dawn", max_cost = 3, exclude_name = held })
        if cards[1] then ctx:play_card(cards[1]) end
    end,
    character_enter_filter = { kind = "Forward", element = "Water", scope = "mine" },
    on_character_enter = function(ctx)
        if not ctx:mark_once_per_turn("alisaie") then return end
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:dull() end
    end,
}
