-- Vaan: (1) When Vaan enters the field, you may play 1 Wind Forward of cost 3
-- or less from your hand onto the field. (2) When Vaan attacks, choose up to 2
-- Backups you control. Activate them.
return {
    on_enter = function(ctx)
        if ctx:can_play_from_hand("Forward", "Wind", 3) and ctx:may() then
            ctx:play_from_hand("Forward", "Wind", 3)
        end
    end,
    on_attack = function(ctx)
        for _, backup in ipairs(ctx:choose_backups(2, "mine", true)) do
            backup:activate()
        end
    end,
}
