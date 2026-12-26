-- Chime (13-127H): When Chime enters the field, choose 2 Forwards opponent
-- controls. Return the first Forward to its owner's hand, dull and Freeze the
-- other.
return {
    on_enter = function(ctx)
        local targets = ctx:choose_targets({ kind = "Forward", scope = "opponent", count = 2 })
        local first, second = targets[1], targets[2]
        if first then first:return_to_hand() end
        if second then
            second:dull()
            second:freeze()
        end
    end,
}
