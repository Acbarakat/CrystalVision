return {
  activated = {
    dull_source = true,
    on_resolve = function(ctx)
      ctx:put_top_card_on_bottom()
    end
  }
}
