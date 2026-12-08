-- Entry breaks a low-cost Backup; Slots' deck reveal effect handles the Forward result.
return { on_enter = function(ctx) local t = ctx:choose_backup_filtered("all", nil, 1); if t then t:destroy() end end,
    activated = { cp_cost = { "Lightning" }, dull_source = true, special_discard = true,
        on_resolve = function(ctx)
            local card = ctx:remove_top_card_from_game()
            if card and card.card_type == "Forward" then
                for _, target in ipairs(ctx:forwards("opponent")) do
                    if not target.permanent.dull then target:deal_damage(7000) end
                end
            end
        end } }
