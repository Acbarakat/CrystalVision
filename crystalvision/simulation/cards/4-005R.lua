-- Garland (4-005R): When Garland enters the field, you may play 1 Fire Backup
-- of cost 3 or less from your hand onto the field dull.
return {
    on_enter = function(ctx)
        ctx:play_from_hand_spec({ kind = "Backup", element = "Fire", max_cost = 3, dull = true, optional = true })
    end,
}
